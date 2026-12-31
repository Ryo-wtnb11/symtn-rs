//! One table of the factorizations with a stacked form: how to run each on a
//! tensor and on a stack, and the law of its result in any valid gauge. The
//! laws hold for the tensor form, and each member of a stack is the tensor
//! form's result, bit for bit on a serial engine for a factorization, and on a device where its
//! small-block kernels solve. Where the device's provider solves, a member
//! meets the laws; for QR and LQ blocks of full rank these determine the
//! compact factors, so they are the Host's.

use crate::common::{for_each_index, linear, Payload};
use crate::prepared::{fz2u1_legs, su2_legs, u1_legs};
use num_complex::Complex64;
use std::cmp::Ordering;
use symtn::bounds::{AdvancedLinalgScalar, FactorScalar};
use symtn::error::{BatchError, FusionAlgebraError, MemberFault, OperationError};
use symtn::sector::{
    charge, CheckedFusionAlgebra, MultiplicityFreeFusion, MultiplicityFreeRigidSymbols,
    SectorCodec, TypedSectorAdmission, U1Irrep, U1,
};
#[cfg(feature = "cuda")]
use symtn::{expert::cuda_transfer_stats, CudaEngine};
use symtn::{
    CpuEngine, Eig, Eigh, Error, GradedSpace, HermitianTol, LeftPolar, LegSelection, Lq, Qr,
    RightPolar, StackedTensor, Svd, Tensor, Truncation,
};
#[cfg(feature = "cuda")]
use symtn_dense::{
    cost::{CudaGroupedGemmCosts, CudaSmallFactorCosts},
    set_cuda_small_factor_costs,
};

trait Rule:
    TypedSectorAdmission<
        Sector = <Self as SectorCodec>::Sector,
        Error = FusionAlgebraError,
        Mode = MultiplicityFreeFusion,
    > + MultiplicityFreeRigidSymbols<Scalar = f64>
    + CheckedFusionAlgebra
    + SectorCodec
{
}
impl<R> Rule for R where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = FusionAlgebraError,
            Mode = MultiplicityFreeFusion,
        > + MultiplicityFreeRigidSymbols<Scalar = f64>
        + CheckedFusionAlgebra
        + SectorCodec
{
}

#[cfg(feature = "cuda")]
use symtn::bounds::CudaFactorizationPayload as DeviceScalar;
#[cfg(not(feature = "cuda"))]
use symtn::bounds::FactorizationScalar as DeviceScalar;

trait Scalar:
    Payload + AdvancedLinalgScalar + DeviceScalar + FactorScalar<Real = f64, Eig = Complex64>
{
    /// A spectrum factor as a tensor of the payload's scalar.
    fn spectrum<R: Rule>(
        engine: &mut CpuEngine,
        s: Tensor<R, f64>,
    ) -> Result<Tensor<R, Self>, Error>;
    /// The tensor in the scalar of its general eigendecomposition.
    fn widen<R: Rule>(engine: &mut CpuEngine, t: &Tensor<R, Self>) -> Tensor<R, Complex64>;
}
macro_rules! scalar {
    ($($d:ty),+) => {$(
        impl Scalar for $d {
            fn spectrum<R: Rule>(
                engine: &mut CpuEngine,
                s: Tensor<R, f64>,
            ) -> Result<Tensor<R, Self>, Error> {
                s.convert(engine)
            }
            fn widen<R: Rule>(
                engine: &mut CpuEngine,
                t: &Tensor<R, Self>,
            ) -> Tensor<R, Complex64> {
                t.convert(engine).unwrap()
            }
        }
    )+};
}
scalar!(f64, Complex64);

/// The factors of one tensor, dense and of scalar `F`.
type Factors<R, F> = Vec<Tensor<R, F>>;
type Split<'a> = (&'a [usize], &'a [usize]);

/// The tensors an operation is defined on.
#[derive(Clone, Copy, PartialEq)]
enum Domain {
    Any,
    Endomorphism,
    Hermitian,
    /// At least as many rows as columns in every coupled sector.
    Tall,
    Wide,
}

/// An operation on a payload `D` with factors of `F`.
struct Row<R: Rule, D: Scalar, F: Scalar = D> {
    name: &'static str,
    on: Domain,
    #[allow(clippy::type_complexity)]
    tensor: Option<fn(&mut CpuEngine, &Tensor<R, D>, Split) -> Result<Factors<R, F>, Error>>,
    /// The factors of every member.
    #[allow(clippy::type_complexity)]
    stack: Option<
        fn(&mut CpuEngine, &StackedTensor<R, D>, Split) -> Result<Vec<Factors<R, F>>, BatchError>,
    >,
    /// `tensor` on the tensor's copy on the device.
    #[cfg(feature = "cuda")]
    #[allow(clippy::type_complexity)]
    cuda_tensor: Option<
        fn(&mut CpuEngine, &mut CudaEngine, &Tensor<R, D>, Split) -> Result<Factors<R, F>, Error>,
    >,
    /// `stack` on the stack's copy on the device.
    #[cfg(feature = "cuda")]
    #[allow(clippy::type_complexity)]
    cuda_stack: Option<
        fn(
            &mut CpuEngine,
            &mut CudaEngine,
            &StackedTensor<R, D>,
            Split,
        ) -> Result<Vec<Factors<R, F>>, BatchError>,
    >,
    #[allow(clippy::type_complexity)]
    law: fn(&mut CpuEngine, &str, &Tensor<R, D>, &[Tensor<R, F>]),
}

macro_rules! dense {
    ($engine:ident, $factor:expr) => {
        $factor.materialize($engine)?
    };
    ($engine:ident, $factor:expr, spectrum) => {{
        let dense = $factor.materialize($engine)?;
        D::spectrum($engine, dense)?
    }};
}

/// `$run` if the device has the form `tensor` or `stack` among `$has`.
#[cfg(feature = "cuda")]
macro_rules! on_cuda {
    (tensor, [tensor $($stack:ident)?], $run:expr) => {
        Some($run)
    };
    (stack, [tensor stack], $run:expr) => {
        Some($run)
    };
    ($form:ident, [$($has:ident)*], $run:expr) => {
        None
    };
}

/// `$method` returning `$result` with the factors `$factor`, on a tensor and
/// on a stack, and on a CUDA device in the forms `$cuda`.
macro_rules! row {
    ($method:ident($($arg:expr)?), $result:pat => [$($factor:ident $($spectrum:ident)?),+], $on:ident, [$($cuda:ident)*], $law:expr) => {
        Row {
            name: stringify!($method),
            on: Domain::$on,
            tensor: Some(|engine, t, (rows, cols)| {
                let $result = t.$method(engine, rows, cols $(, $arg)?)?;
                Ok(vec![$(dense!(engine, $factor $(, $spectrum)?)),+])
            }),
            stack: Some(|engine, t, (rows, cols)| {
                let $result = t.$method(engine, rows, cols $(, $arg)?)?;
                (0..t.len())
                    .map(|i| Ok(vec![$(dense!(engine, $factor.member(engine, i)? $(, $spectrum)?)),+]))
                    .collect()
            }),
            #[cfg(feature = "cuda")]
            cuda_tensor: on_cuda!(tensor, [$($cuda)*], |engine, cuda, t, (rows, cols)| {
                let $result = t.place(cuda)?.$method(cuda, rows, cols $(, $arg)?)?;
                $(let $factor = $factor.place(engine)?;)+
                Ok(vec![$(dense!(engine, $factor $(, $spectrum)?)),+])
            }),
            #[cfg(feature = "cuda")]
            cuda_stack: on_cuda!(stack, [$($cuda)*], |engine, cuda, t, (rows, cols)| {
                let $result = t.place(cuda)?.$method(cuda, rows, cols $(, $arg)?)?;
                $(let $factor = $factor.place(engine)?;)+
                (0..t.len())
                    .map(|i| Ok(vec![$(dense!(engine, $factor.member(engine, i)? $(, $spectrum)?)),+]))
                    .collect()
            }),
            law: $law,
        }
    };
}

fn table<R: Rule, D: Scalar>() -> Vec<Row<R, D>> {
    vec![
        row!(qr_compact(), Qr { q, r } => [q, r], Any, [tensor stack], |engine, what, t, f| {
            product(engine, what, &f[0], &f[1], t);
            isometry(engine, what, &f[0]);
            triangular(engine, what, &f[1]);
        }),
        row!(qr_full(), Qr { q, r } => [q, r], Any, [tensor stack], |engine, what, t, f| {
            product(engine, what, &f[0], &f[1], t);
            unitary(engine, what, &f[0]);
            triangular(engine, what, &f[1]);
        }),
        row!(lq_compact(), Lq { l, q } => [l, q], Any, [tensor stack], |engine, what, t, f| {
            product(engine, what, &f[0], &f[1], t);
            let q_dagger = dagger(engine, &f[1]);
            isometry(engine, what, &q_dagger);
            let l_dagger = dagger(engine, &f[0]);
            triangular(engine, what, &l_dagger);
        }),
        row!(lq_full(), Lq { l, q } => [l, q], Any, [tensor stack], |engine, what, t, f| {
            product(engine, what, &f[0], &f[1], t);
            unitary(engine, what, &f[1]);
            let l_dagger = dagger(engine, &f[0]);
            triangular(engine, what, &l_dagger);
        }),
        row!(left_null(), n => [n], Any, [tensor stack], |engine, what, t, f| null(engine, what, t, &f[0])),
        row!(right_null(), n => [n], Any, [tensor stack], |engine, what, t, f| {
            let (t_dagger, n_dagger) = (dagger(engine, t), dagger(engine, &f[0]));
            null(engine, what, &t_dagger, &n_dagger);
        }),
        row!(svd_compact(), Svd { u, s, vh } => [u, s spectrum, vh], Any, [tensor stack], |engine, what, t, f| {
            singular_values(engine, what, t, f);
            isometry(engine, what, &f[0]);
            let vh_dagger = dagger(engine, &f[2]);
            isometry(engine, what, &vh_dagger);
        }),
        row!(svd_full(), Svd { u, s, vh } => [u, s spectrum, vh], Any, [tensor stack], |engine, what, t, f| {
            singular_values(engine, what, t, f);
            unitary(engine, what, &f[0]);
            unitary(engine, what, &f[2]);
        }),
        row!(left_polar(), LeftPolar { w, p } => [w, p], Tall, [tensor stack], |engine, what, t, f| {
            product(engine, what, &f[0], &f[1], t);
            isometry(engine, what, &f[0]);
            positive(engine, what, &f[1]);
        }),
        row!(right_polar(), RightPolar { p, wh } => [p, wh], Wide, [tensor stack], |engine, what, t, f| {
            product(engine, what, &f[0], &f[1], t);
            let w = dagger(engine, &f[1]);
            isometry(engine, what, &w);
            positive(engine, what, &f[0]);
        }),
        row!(eigh_full(HermitianTol::DEFAULT), Eigh { d, v } => [d spectrum, v], Hermitian, [tensor stack], |engine, what, t, f| {
            let (d, v): (&Tensor<R, D>, _) = (&f[0], &f[1]);
            unitary(engine, what, v);
            let tv = t.compose(engine, v).unwrap();
            product(engine, what, v, d, &tv);
            for (sector, d) in sector_matrices!(engine, d) {
                let values: Vec<_> = (0..d.rows).map(|i| d.at(i, i).re).collect();
                assert!(values.is_sorted(), "{what} {sector:?}: ascending {values:?}");
            }
        }),
        row!(inv(), x => [x], Endomorphism, [tensor stack], |engine, what, t, f| {
            let one = Tensor::isomorphism(engine, &t.codomain(), &t.codomain()).unwrap();
            product(engine, what, t, &f[0], &one);
            product(engine, what, &f[0], t, &one);
        }),
        row!(exp(), x => [x], Endomorphism, [tensor stack], |engine, what, t, f| {
            let (rows, cols) = split(t);
            let minus = t.scale(engine, D::entry(-1.0, 0.0)).unwrap();
            let minus = minus.exp(engine, &rows, &cols).unwrap();
            let unit = f[0].compose(engine, &minus).unwrap();
            let one = Tensor::isomorphism(engine, &t.codomain(), &t.codomain()).unwrap();
            let (a, b) = (f[0].norm(engine).unwrap(), minus.norm(engine).unwrap());
            let error = unit
                .axpby(engine, D::entry(1.0, 0.0), &one, D::entry(-1.0, 0.0))
                .unwrap();
            // `exp(t)` may be large where `exp(-t)` is small.
            let error = error.norm(engine).unwrap();
            assert!(error <= 1e-12 * (a * b).max(1.0), "{what}: {error:e}");
        }),
        row!(pinv(RCOND), p => [p], Any, [tensor stack], |engine, what, t, f| moore_penrose(engine, what, t, &f[0])),
    ]
}

/// The operations with complex factors whatever the payload.
fn general_table<R: Rule, D: Scalar>() -> Vec<Row<R, D, Complex64>> {
    vec![
        row!(eig_full(), Eig { d, v } => [d, v], Endomorphism, [], |engine, what, t, f| {
            let (d, v) = (&f[0], &f[1]);
            let tv = D::widen(engine, t).compose(engine, v).unwrap();
            product(engine, what, v, d, &tv);
            let gram = dagger(engine, v).compose(engine, v).unwrap();
            for (sector, gram) in sector_matrices!(engine, &gram) {
                let unit = (0..gram.rows).all(|i| (gram.at(i, i) - 1.0).norm() < 1e-12);
                assert!(unit, "{what} {sector:?}: unit eigenvectors");
            }
            for (sector, d) in sector_matrices!(engine, d) {
                let values: Vec<_> = (0..d.rows).map(|i| (d.at(i, i).re, d.at(i, i).im)).collect();
                assert!(values.is_sorted(), "{what} {sector:?}: order {values:?}");
            }
        }),
    ]
}

fn dagger<R: Rule, D: Scalar>(engine: &mut CpuEngine, t: &Tensor<R, D>) -> Tensor<R, D> {
    t.adjoint(engine).unwrap().materialize(engine).unwrap()
}

fn close<R: Rule, D: Scalar>(
    engine: &mut CpuEngine,
    what: &str,
    actual: &Tensor<R, D>,
    expected: &Tensor<R, D>,
) {
    let (one, minus) = (D::entry(1.0, 0.0), D::entry(-1.0, 0.0));
    let error = actual.axpby(engine, one, expected, minus).unwrap();
    let (error, scale) = (error.norm(engine).unwrap(), expected.norm(engine).unwrap());
    assert!(error <= 1e-12 * scale.max(1.0), "{what}: {error:e}");
}

fn product<R: Rule, D: Scalar>(
    engine: &mut CpuEngine,
    what: &str,
    a: &Tensor<R, D>,
    b: &Tensor<R, D>,
    expected: &Tensor<R, D>,
) {
    let actual = a.compose(engine, b).unwrap();
    close(engine, &format!("{what} product"), &actual, expected);
}

fn isometry<R: Rule, D: Scalar>(engine: &mut CpuEngine, what: &str, x: &Tensor<R, D>) {
    let one = Tensor::isomorphism(engine, &x.domain(), &x.domain()).unwrap();
    let x_dagger = dagger(engine, x);
    product(engine, &format!("{what} isometry"), &x_dagger, x, &one);
}

fn unitary<R: Rule, D: Scalar>(engine: &mut CpuEngine, what: &str, x: &Tensor<R, D>) {
    isometry(engine, what, x);
    let x_dagger = dagger(engine, x);
    isometry(engine, what, &x_dagger);
}

/// `u s vh` is `t`, and every sector matrix of `s` is diagonal with
/// descending non-negative entries.
fn singular_values<R: Rule, D: Scalar>(
    engine: &mut CpuEngine,
    what: &str,
    t: &Tensor<R, D>,
    f: &[Tensor<R, D>],
) {
    let us = f[0].compose(engine, &f[1]).unwrap();
    product(engine, what, &us, &f[2], t);
    for (sector, s) in sector_matrices!(engine, &f[1]) {
        let mut last = f64::INFINITY;
        for i in 0..s.rows {
            for j in 0..s.cols {
                let value = s.at(i, j);
                let holds = value.im == 0.0
                    && if i == j {
                        let holds = (0.0..=last).contains(&value.re);
                        last = value.re;
                        holds
                    } else {
                        value.re == 0.0
                    };
                assert!(holds, "{what} {sector:?}: ({i}, {j}) = {value}");
            }
        }
    }
}

/// A relative cutoff that discards some singular values of the members.
const RCOND: f64 = 0.4;

/// The four Moore-Penrose conditions of `p` on `t` without its singular
/// values below the cutoff, which is relative to the largest of all sectors.
fn moore_penrose<R: Rule, D: Scalar>(
    engine: &mut CpuEngine,
    what: &str,
    t: &Tensor<R, D>,
    p: &Tensor<R, D>,
) {
    let (rows, cols) = split(t);
    let truncation = Truncation::relative_inf_cutoff(RCOND);
    let (Svd { u, s, vh }, _) = t.svd_trunc(engine, &rows, &cols, &truncation).unwrap();
    let s = D::spectrum(engine, s).unwrap();
    let us = u.compose(engine, &s).unwrap();
    let kept = us.compose(engine, &vh).unwrap();

    let onto_rows = kept.compose(engine, p).unwrap();
    let onto_cols = p.compose(engine, &kept).unwrap();
    product(engine, what, &onto_rows, &kept, &kept);
    product(engine, what, &onto_cols, p, p);
    for projector in [onto_rows, onto_cols] {
        let adjoint = dagger(engine, &projector);
        close(engine, &format!("{what} Hermitian"), &adjoint, &projector);
    }
}

/// `p` is Hermitian with no negative eigenvalue.
fn positive<R: Rule, D: Scalar>(engine: &mut CpuEngine, what: &str, p: &Tensor<R, D>) {
    let p_dagger = dagger(engine, p);
    close(engine, &format!("{what} Hermitian"), &p_dagger, p);
    let (rows, cols) = split(p);
    let spectra = p
        .eigh_vals(engine, &rows, &cols, HermitianTol::DEFAULT)
        .unwrap();
    let scale = p.norm(engine).unwrap();
    for spectrum in spectra {
        for value in spectrum.values {
            assert!(value >= -1e-12 * scale, "{what}: eigenvalue {value:e}");
        }
    }
}

/// Every sector matrix of `r : W <- domain` is upper triangular with a real
/// positive diagonal, in the stored column-major order of the sector.
fn triangular<R: Rule, D: Scalar>(engine: &mut CpuEngine, what: &str, r: &Tensor<R, D>) {
    let r = snapshot!(engine, r);
    for (trees, block) in &r.blocks {
        let sector = r
            .blocks
            .iter()
            .filter(|(t, _)| t.coupled() == trees.coupled());
        let start = sector.map(|(_, block)| block.offset).min().unwrap();
        let order = block.shape[0];
        for_each_index(&block.shape, |index| {
            let at = linear(block, index);
            let (i, j) = ((at - start) % order, (at - start) / order);
            let (re, im) = r.data[at].parts();
            let holds = match i.cmp(&j) {
                Ordering::Less => true,
                Ordering::Equal => re > 0.0 && im.abs() <= 1e-14 * re,
                Ordering::Greater => (re, im) == (0.0, 0.0),
            };
            assert!(
                holds,
                "{what} {:?}: ({i}, {j}) = {re} + {im}i",
                trees.coupled()
            );
        });
    }
}

/// `n` spans the left null space of `t`: `n† n = 1`, `n† t = 0`, and
/// `rows - cols` directions in each codomain sector with more rows than
/// columns, no other sector.
fn null<R: Rule, D: Scalar>(
    engine: &mut CpuEngine,
    what: &str,
    t: &Tensor<R, D>,
    n: &Tensor<R, D>,
) {
    isometry(engine, what, n);
    let annihilated = dagger(engine, n).compose(engine, t).unwrap();
    let zero = annihilated.zeros_like(engine).unwrap();
    close(engine, &format!("{what} annihilates"), &annihilated, &zero);

    let codomain: Tensor<R, D> = Tensor::isomorphism(engine, &t.codomain(), &t.codomain()).unwrap();
    let blocks = sector_matrices!(engine, t);
    let expected: Vec<_> = sector_matrices!(engine, &codomain)
        .into_iter()
        .filter_map(|(sector, whole)| {
            let cols = blocks
                .iter()
                .find(|(s, _)| *s == sector)
                .map_or(0, |(_, m)| m.cols);
            (whole.rows > cols).then(|| (sector, [whole.rows, whole.rows - cols]))
        })
        .collect();
    let actual: Vec<_> = sector_matrices!(engine, n)
        .into_iter()
        .map(|(sector, n)| (sector, [n.rows, n.cols]))
        .collect();
    assert!(actual == expected, "{what}: null dimensions");
}

/// Random members of several shapes over legs `v` and `w`, where `w` lacks a
/// sector of `v`: tall and wide sectors, several trees per sector, and
/// sectors on one side only. The last group is Hermitian.
#[allow(clippy::type_complexity)]
fn groups<R: Rule, D: Scalar>(
    v: &GradedSpace<R>,
    w: &GradedSpace<R>,
) -> Vec<(String, bool, Vec<Tensor<R, D>>)> {
    let engine = &mut CpuEngine::serial();
    let dual = v.dual().unwrap();
    let mut group = |name: &str, codomain: &[&GradedSpace<R>], domain: &[&GradedSpace<R>]| {
        let members = (1..18)
            .map(|seed| {
                let (codomain, domain) = (codomain.iter().copied(), domain.iter().copied());
                Tensor::rand_with_seed(engine, codomain, domain, seed).unwrap()
            })
            .collect::<Vec<_>>();
        (name.to_owned(), false, members)
    };
    let mut groups = vec![
        group("v v <- w", &[v, v], &[w]),
        group("w <- v v", &[w], &[v, v]),
        group("v w <- v", &[v, w], &[v]),
        group("v <- w", &[v], &[w]),
        group("v* v <- v* v", &[&dual, v], &[&dual, v]),
    ];
    let engine = &mut CpuEngine::serial();
    let one = D::entry(1.0, 0.0);
    let hermitian = groups[4]
        .2
        .iter()
        .map(|x| {
            let x_dagger = x.adjoint(engine).unwrap();
            x.axpby(engine, one, &x_dagger, one).unwrap()
        })
        .collect();
    groups.push(("hermitian".to_owned(), true, hermitian));
    groups
}

/// Runs `check` on every group of the semantic matrix, with `cuda` if given.
macro_rules! for_each_group {
    ($check:ident $(, $cuda:ident)?) => {{
        fn run<R: Rule, D: Scalar>(
            $($cuda: &mut CudaEngine,)?
            rule: &str,
            (v, w): (GradedSpace<R>, GradedSpace<R>),
        ) {
            for (group, hermitian, members) in groups::<R, D>(&v, &w) {
                let what = format!("{rule} {} {group}", D::NAME);
                $check($($cuda,)? &what, hermitian, &members);
            }
        }
        let u1 = |legs: &[(i64, usize)]| {
            GradedSpace::new(U1, legs.iter().map(|&(q, n)| (charge(q), n))).unwrap()
        };
        run::<_, f64>($($cuda,)? "u1", u1_legs());
        run::<_, Complex64>($($cuda,)? "u1", u1_legs());
        run::<_, f64>($($cuda,)? "su2", su2_legs());
        run::<_, Complex64>($($cuda,)? "su2", su2_legs());
        run::<_, f64>($($cuda,)? "fz2u1", fz2u1_legs());
        run::<_, Complex64>($($cuda,)? "fz2u1", fz2u1_legs());
        // No common sector, and legs with empty sectors or nothing else.
        run::<_, f64>($($cuda,)? "disjoint", (u1(&[(1, 2)]), u1(&[(5, 3)])));
        run::<_, f64>(
            $($cuda,)?
            "empty sector",
            (u1(&[(0, 2), (1, 0)]), u1(&[(0, 0), (1, 3)])),
        );
        run::<_, f64>($($cuda,)? "empty", (u1(&[(0, 2)]), u1(&[(0, 0)])));
    }};
}

fn split<R: Rule, D: Scalar>(t: &Tensor<R, D>) -> (Vec<usize>, Vec<usize>) {
    let nout = t.codomain_rank();
    (
        (0..nout).collect(),
        (nout..nout + t.domain_rank()).collect(),
    )
}

/// Whether `on` holds `t`, one of the members of a group that is or is not
/// `hermitian`.
fn defined<R: Rule, D: Scalar>(on: Domain, hermitian: bool, t: &Tensor<R, D>) -> bool {
    let engine = &mut CpuEngine::serial();
    let mut orders = |space: &[GradedSpace<R>]| {
        let one: Tensor<R, D> = Tensor::isomorphism(engine, space, space).unwrap();
        let blocks = sector_matrices!(engine, &one).into_iter();
        blocks
            .map(|(sector, m)| (sector, m.rows))
            .collect::<Vec<_>>()
    };
    let (rows, cols) = (orders(&t.codomain()), orders(&t.domain()));
    let covers = |large: &[_], small: &[_]| {
        small
            .iter()
            .all(|(sector, n)| large.iter().any(|(s, m)| s == sector && m >= n))
    };
    match on {
        Domain::Any => true,
        Domain::Endomorphism => t.codomain() == t.domain(),
        Domain::Hermitian => hermitian,
        Domain::Tall => covers(&rows, &cols),
        Domain::Wide => covers(&cols, &rows),
    }
}

fn check_laws<R: Rule, D: Scalar>(what: &str, hermitian: bool, members: &[Tensor<R, D>]) {
    check_rows_laws(table(), what, hermitian, members);
    check_rows_laws(general_table(), what, hermitian, members);
}

fn check_rows_laws<R: Rule, D: Scalar, F: Scalar>(
    table: Vec<Row<R, D, F>>,
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    let engine = &mut CpuEngine::serial();
    let (rows, cols) = split(&members[0]);
    for row in table {
        let Some(tensor) = row.tensor else { continue };
        if !defined(row.on, hermitian, &members[0]) {
            continue;
        }
        for t in &members[..3] {
            let factors = tensor(engine, t, (&rows, &cols)).unwrap();
            (row.law)(engine, &format!("{} {what}", row.name), t, &factors);
        }
    }
}

#[test]
fn host_tensor_laws() {
    for_each_group!(check_laws);
}

fn check_members<R: Rule, D: Scalar>(what: &str, hermitian: bool, members: &[Tensor<R, D>]) {
    check_rows_members(table(), what, hermitian, members);
    check_rows_members(general_table(), what, hermitian, members);
}

fn check_rows_members<R: Rule, D: Scalar, F: Scalar>(
    table: Vec<Row<R, D, F>>,
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    // One engine, whose scratch a larger or smaller stack used before.
    let engine = &mut CpuEngine::serial();
    let (rows, cols) = split(&members[0]);
    for row in table {
        let (Some(tensor), Some(stack)) = (row.tensor, row.stack) else {
            continue;
        };
        if !defined(row.on, hermitian, &members[0]) {
            continue;
        }
        for count in [1, members.len(), 3] {
            let packed = StackedTensor::pack(&members[..count]).unwrap();
            let factors = stack(engine, &packed, (&rows, &cols)).unwrap();
            for (i, (actual, t)) in factors.iter().zip(members).enumerate() {
                let expected = tensor(engine, t, (&rows, &cols)).unwrap();
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.iter().zip(&expected) {
                    let what = format!("{} {what} member {i} of {count}", row.name);
                    assert!(
                        actual.structure_signature() == expected.structure_signature(),
                        "{what}: space"
                    );
                    if row.name == "pinv" {
                        // The products of a stack are another kernel's.
                        close(engine, &what, actual, expected);
                        continue;
                    }
                    let (actual, expected) = (actual.dense_data(), expected.dense_data());
                    assert!(actual.unwrap() == expected.unwrap(), "{what}: bits");
                }
            }
        }
    }
}

#[test]
fn host_stack_members() {
    for_each_group!(check_members);
}

/// Sends every block of `cuda`'s factorizations, and every product of their
/// factors, to symtn's kernels, or each to its own provider call.
#[cfg(feature = "cuda")]
fn route(cuda: &mut CudaEngine, kernel: bool) {
    let (solve, multiply) = match kernel {
        true => (
            CudaSmallFactorCosts::ALL_KERNEL,
            CudaGroupedGemmCosts::ALL_GROUPED,
        ),
        false => (
            CudaSmallFactorCosts::ALL_PER_BLOCK,
            CudaGroupedGemmCosts::ALL_INDIVIDUAL,
        ),
    };
    set_cuda_small_factor_costs(cuda, Some(solve));
    symtn_operations::set_cuda_grouped_gemm_costs(cuda, Some(multiply));
}

/// `$vals` of a stack holds the values of each member's own `$vals`, one
/// member after the other, and to rounding the diagonal of the factor `$d` of
/// `$full`.
macro_rules! check_values {
    ($what:ident, $members:ident, $vals:ident, $full:ident . $d:ident $(, $arg:expr)?) => {{
        let engine = &mut CpuEngine::serial();
        let (rows, cols) = split(&$members[0]);
        for count in [1, $members.len(), 3] {
            let what = format!("{} {} of {count}", stringify!($vals), $what);
            let stack = StackedTensor::pack(&$members[..count]).unwrap();
            let spectra = stack.$vals(engine, &rows, &cols $(, $arg)?).unwrap();
            for (i, t) in $members[..count].iter().enumerate() {
                let own = t.$vals(engine, &rows, &cols $(, $arg)?).unwrap();
                assert_eq!(spectra.len(), own.len(), "{what}: sectors");
                for (all, own) in spectra.iter().zip(&own) {
                    let n = own.values.len();
                    assert!(all.sector == own.sector, "{what}: sector");
                    assert_eq!(all.values.len(), n * count, "{what}: length");
                    assert!(all.values[i * n..][..n] == own.values, "{what} member {i}: bits");
                }
            }
            let full = stack.$full(engine, &rows, &cols $(, $arg)?).unwrap();
            let full = full.$d.diagview(engine).unwrap();
            for all in &spectra {
                let expected = full.iter().find(|full| full.sector == all.sector);
                let expected = expected.map_or(&[][..], |full| &full.values);
                assert_eq!(all.values.len(), expected.len(), "{what}: length");
                for (&value, &expected) in all.values.iter().zip(expected) {
                    let error = (Complex64::from(value) - Complex64::from(expected)).norm();
                    assert!(error < 1e-10, "{what}: {value} {expected}");
                }
            }
        }
    }};
}

fn check_spectra<R: Rule, D: Scalar>(what: &str, hermitian: bool, members: &[Tensor<R, D>]) {
    check_values!(what, members, svd_vals, svd_compact.s);
    if hermitian {
        let tol = HermitianTol::DEFAULT;
        check_values!(what, members, eigh_vals, eigh_full.d, tol);
    }
    if defined(Domain::Endomorphism, hermitian, &members[0]) {
        check_values!(what, members, eig_vals, eig_full.d);
    }
}

/// One right-hand side per divisor, on fewer sectors.
fn right_hand_sides<R: Rule, D: Scalar>(
    engine: &mut CpuEngine,
    divisors: &[Tensor<R, D>],
) -> Vec<Tensor<R, D>> {
    let (codomain, domain) = (divisors[0].codomain(), &divisors[0].domain()[..1]);
    (0..divisors.len() as u64)
        .map(|seed| Tensor::rand_with_seed(engine, &codomain, domain, 100 + seed).unwrap())
        .collect()
}

/// `a x = b` for right-hand sides on fewer sectors than `a`, and member `i`
/// of a stacked solve is the solve of the members `i`.
fn check_solve<R: Rule, D: Scalar>(what: &str, hermitian: bool, members: &[Tensor<R, D>]) {
    if !defined(Domain::Endomorphism, hermitian, &members[0]) {
        return;
    }
    let engine = &mut CpuEngine::serial();
    let (rows, cols) = split(&members[0]);
    let rhs = right_hand_sides(engine, members);
    let (rhs_rows, rhs_cols) = split(&rhs[0]);
    for count in [1, members.len(), 3] {
        let a = StackedTensor::pack(&members[..count]).unwrap();
        let b = StackedTensor::pack(&rhs[..count]).unwrap();
        let x = a.solve(engine, &rows, &cols, &b, &rhs_rows, &rhs_cols);
        let x = x.unwrap();
        for (i, (a, b)) in members.iter().zip(&rhs).take(count).enumerate() {
            let what = format!("solve {what} member {i} of {count}");
            let x = x.member(engine, i).unwrap();
            product(engine, &what, a, &x, b);
            let own = a.solve(engine, &rows, &cols, b, &rhs_rows, &rhs_cols);
            let own = own.unwrap();
            assert!(
                x.structure_signature() == own.structure_signature(),
                "{what}: space"
            );
            assert!(
                x.dense_data().unwrap() == own.dense_data().unwrap(),
                "{what}: bits"
            );
        }
    }
}

#[test]
fn stacked_solve() {
    for_each_group!(check_solve);
}

/// `a x = b` for the tensor and for every member, with one upload and one
/// download whatever the members, and none where no divisor block has a
/// right-hand side.
#[cfg(feature = "cuda")]
fn check_cuda_solve<R: Rule, D: Scalar>(
    cuda: &mut CudaEngine,
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    if !defined(Domain::Endomorphism, hermitian, &members[0]) {
        return;
    }
    let engine = &mut CpuEngine::serial();
    let (rows, cols) = split(&members[0]);
    let rhs = right_hand_sides(engine, members);
    let (rhs_rows, rhs_cols) = split(&rhs[0]);
    // The right-hand sides have the divisors' codomain, so each of their
    // blocks has a divisor.
    let solves = !rhs[0].dense_data().unwrap().is_empty();

    let [a, b] = [&members[0], &rhs[0]].map(|t| t.place(cuda).unwrap());
    let x = a.solve(cuda, &rows, &cols, &b, &rhs_rows, &rhs_cols);
    let x = x.unwrap().place(engine).unwrap();
    product(engine, &format!("solve {what}"), &members[0], &x, &rhs[0]);

    let calls = [1, members.len()].map(|count| {
        let [a, b] = [members, &rhs[..]].map(|all| {
            let stack = StackedTensor::pack(&all[..count]).unwrap();
            stack.place(cuda).unwrap()
        });
        let before = cuda_transfer_stats();
        let x = a.solve(cuda, &rows, &cols, &b, &rhs_rows, &rhs_cols);
        let after = cuda_transfer_stats();
        let x = x.unwrap().place(engine).unwrap();
        for (i, (a, b)) in members.iter().zip(&rhs).take(count).enumerate() {
            let what = format!("solve {what} member {i} of {count}");
            let x = x.member(engine, i).unwrap();
            product(engine, &what, a, &x, b);
        }
        let transfers = [
            after.h2d_calls - before.h2d_calls,
            after.d2h_calls - before.d2h_calls,
        ];
        assert_eq!(transfers, [solves as u64; 2], "solve {what}: transfers");
        [
            after.solver_calls - before.solver_calls,
            after.copy_calls - before.copy_calls,
        ]
    });
    assert_eq!(calls[0], calls[1], "solve {what}: submissions");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_solve() {
    let cuda = &mut crate::common::cuda_engine();
    for_each_group!(check_cuda_solve, cuda);
}

/// `[a b; c d]` on one leg of charge 0, next to a sector `[1]`.
fn square(engine: &mut CpuEngine, [a, b, c, d]: [f64; 4]) -> Tensor<U1, f64> {
    let leg = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)]).unwrap();
    Tensor::from_subblock_fn(engine, [&leg], [&leg], |trees, at| {
        if *trees.coupled() == U1Irrep::new(1).unwrap() {
            1.0
        } else {
            [[a, b], [c, d]][at[0]][at[1]]
        }
    })
    .unwrap()
}

/// Every singular member is named, on one lane and on several, and none of
/// the others is returned.
#[test]
fn every_singular_member_is_named() {
    let pool = symtn::Pool::builder().threads(4).build().unwrap();
    for engine in [&mut CpuEngine::serial(), &mut CpuEngine::new(pool)] {
        let members: Vec<_> = (0..9)
            .map(|i| {
                let last = if [2, 7].contains(&i) { 4.0 } else { 5.0 };
                square(engine, [1.0, 2.0, 2.0, last])
            })
            .collect();
        let stack = StackedTensor::pack(&members).unwrap();
        let split: Split = (&[0], &[1]);
        let expected = Some(BatchError::MemberRejected {
            members: vec![(2, MemberFault::Singular), (7, MemberFault::Singular)],
        });
        let inverse = stack.inv(engine, split.0, split.1).err();
        assert_eq!(inverse, expected);
        let solution = stack.solve(engine, split.0, split.1, &stack, split.0, split.1);
        assert_eq!(solution.err(), expected);
    }
}

/// A good call returns the same bits as the first call of its engine, warm and
/// right after a call that failed on a singular member, a non-finite entry or
/// malformed leg roles.
#[test]
fn a_failed_call_leaves_the_engine_usable() {
    let pool = symtn::Pool::builder().threads(4).build().unwrap();
    for engine in [&mut CpuEngine::serial(), &mut CpuEngine::new(pool)] {
        let stack = |engine: &mut CpuEngine, last: f64| {
            let good = square(engine, [1.0, 2.0, 2.0, 5.0]);
            let other = square(engine, [1.0, 2.0, 2.0, last]);
            StackedTensor::pack(&[good.clone(), other, good]).unwrap()
        };
        let good = stack(engine, 6.0);
        let (singular, infinite) = (stack(engine, 4.0), stack(engine, f64::INFINITY));
        let mut call = |stack: &StackedTensor<_, f64>, cols: &[usize]| {
            let results = [
                stack.inv(engine, &[0], cols),
                stack.solve(engine, &[0], cols, &good, &[0], &[1]),
                stack.exp(engine, &[0], cols),
            ];
            results.map(|result| {
                let result = result.ok()?;
                let members = (0..3).map(|i| result.member(engine, i).unwrap());
                Some(members.map(|t| t.dense_data().unwrap().to_vec()).collect())
            })
        };
        let first: [Option<Vec<Vec<f64>>>; 3] = call(&good, &[1]);
        assert!(first.iter().all(Option::is_some));
        assert_eq!(call(&good, &[1]), first, "warm");
        for (what, bad, cols, refused) in [
            ("singular", &singular, &[1][..], [true, true, false]),
            ("non-finite", &infinite, &[1], [false, false, true]),
            ("legs", &good, &[0], [true; 3]),
        ] {
            assert_eq!(call(bad, cols).map(|r| r.is_none()), refused, "{what}");
            assert_eq!(call(&good, &[1]), first, "after {what}");
        }
    }
}

/// As on the Host; a tensor's singular block is its solver's failure.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_every_singular_member_is_named() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let members = [5.0, 5.0, 4.0, 5.0, 4.0].map(|last| square(engine, [1.0, 2.0, 2.0, last]));
    let (rows, cols): Split = (&[0], &[1]);
    let stack = StackedTensor::pack(&members).unwrap();
    let stack = stack.place(cuda).unwrap();
    let expected = Some(BatchError::MemberRejected {
        members: vec![(2, MemberFault::Singular), (4, MemberFault::Singular)],
    });
    assert_eq!(stack.inv(cuda, rows, cols).err(), expected);
    let solution = stack.solve(cuda, rows, cols, &stack, rows, cols);
    assert_eq!(solution.err(), expected);

    let singular = members[2].place(cuda).unwrap();
    let inverse = singular.inv(cuda, rows, cols).err();
    let solution = singular.solve(cuda, rows, cols, &singular, rows, cols);
    for error in [inverse, solution.err()] {
        assert!(
            matches!(
                error,
                Some(Error::Operation(ref error)) if matches!(
                    **error,
                    OperationError::Dense(symtn_dense::DenseError::NumericalFailure { .. })
                )
            ),
            "{error:?}"
        );
    }
}

/// On one engine, calls that fail or carry non-finite members change neither
/// the finite members nor later results, and repeated calls allocate no more.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_solves_after_refused_and_non_finite_calls() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let (rows, cols): Split = (&[0], &[1]);
    let good = [5.0, 7.0, 5.5].map(|last| square(engine, [1.0, 2.0, 2.0, last]));
    let singular = [5.0, 4.0, 5.5].map(|last| square(engine, [1.0, 2.0, 2.0, last]));
    let odd = [f64::NAN, 5.0, f64::INFINITY].map(|last| square(engine, [1.0, 2.0, 2.0, last]));
    let [good_stack, singular, odd_stack] = [&good, &singular, &odd].map(|members| {
        let stack = StackedTensor::pack(members).unwrap();
        stack.place(cuda).unwrap()
    });
    let one = Tensor::isomorphism(engine, &good[0].codomain(), &good[0].codomain()).unwrap();
    let allocations: Vec<_> = (0..4)
        .map(|round| {
            let before = cuda_transfer_stats();
            let inverse = good_stack.inv(cuda, rows, cols).unwrap();
            let unit = good_stack.solve(cuda, rows, cols, &good_stack, rows, cols);
            let after = cuda_transfer_stats();
            let inverse = inverse.place(engine).unwrap();
            let unit = unit.unwrap().place(engine).unwrap();
            for (i, t) in good.iter().enumerate() {
                let what = format!("round {round} member {i}");
                let x = inverse.member(engine, i).unwrap();
                product(engine, &what, t, &x, &one);
                let unit = unit.member(engine, i).unwrap();
                close(engine, &what, &unit, &one);
            }

            let rejected = Some(BatchError::MemberRejected {
                members: vec![(1, MemberFault::Singular)],
            });
            assert_eq!(singular.inv(cuda, rows, cols).err(), rejected);
            let refused = singular.solve(cuda, rows, cols, &good_stack, rows, cols);
            assert_eq!(refused.err(), rejected);

            let inverse = odd_stack.inv(cuda, rows, cols).unwrap();
            let inverse = inverse.place(engine).unwrap();
            let x = inverse.member(engine, 1).unwrap();
            product(engine, "next to non-finite members", &odd[1], &x, &one);
            let solution = odd_stack.solve(cuda, rows, cols, &good_stack, rows, cols);
            let solution = solution.unwrap().place(engine).unwrap();
            let x = solution.member(engine, 1).unwrap();
            product(engine, "next to non-finite members", &odd[1], &x, &good[1]);
            for result in [inverse, solution] {
                let nan = result.member(engine, 0).unwrap();
                assert!(nan.dense_data().unwrap().iter().any(|x| x.is_nan()));
            }
            after.device_allocs - before.device_allocs
        })
        .collect();
    assert!(
        allocations[1..]
            .iter()
            .all(|&count| count == allocations[1]),
        "{allocations:?}"
    );
}

/// Sectors of orders 4 and 128. Two members of the first are faster as one
/// batch, two of the second one by one; both give the inverse, the solution and
/// the exponential, and name a singular member whose zero pivot is not the last.
/// A NaN in the large sector, or one that arises in its elimination, goes through
/// as a NaN and is not a singular block.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_solves_on_both_lu_routes() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let (rows, cols): Split = (&[0], &[1]);
    let orders = [4, 128];
    let leg = GradedSpace::new(U1, [(charge(0), 4), (charge(1), 128)]).unwrap();
    // Nearly a cyclic shift, so that every pivot is off the diagonal, but for
    // what `change` replaces, by sector, row and column.
    let mut tensor = |seed: usize, change: &dyn Fn(usize, usize, usize) -> Option<f64>| {
        Tensor::from_subblock_fn(engine, [&leg], [&leg], |trees, at| {
            let sector = usize::from(*trees.coupled() == U1Irrep::new(1).unwrap());
            let (n, row, col) = (orders[sector], at[0], at[1]);
            let small = ((7 * row + 3 * col + seed) % 11) as f64 / (22 * n) as f64;
            let shift = f64::from(col == (row + 1) % n);
            change(sector, row, col).unwrap_or(shift + small)
        })
        .unwrap()
    };
    let good = [1, 2].map(|seed| tensor(seed, &|_, _, _| None));
    let singular = [0, 1].map(|bad| {
        tensor(3, &|sector, _, col| {
            (sector == bad && col == 1).then_some(0.0)
        })
    });
    // Each NaN reaches the last pivot, and so every entry of the solution.
    let nan = [0, 127].map(|bad| {
        tensor(4, &|sector, row, col| {
            (sector == 1 && row == bad && col == bad).then_some(f64::NAN)
        })
    });
    // The second column becomes `[h, -inf, -inf]`, so the third pivot is a NaN.
    const H: f64 = 1.5e308;
    let corner = [[1.0, H, 0.0], [0.99, -H, 0.0], [0.99, -H, 1.0]];
    let overflow = tensor(0, &|sector, row, col| {
        let inside = corner.get(row).and_then(|row| row.get(col));
        (sector == 1).then(|| inside.copied().unwrap_or(f64::from(row == col)))
    });
    let one = Tensor::isomorphism(engine, &good[0].codomain(), &good[0].codomain()).unwrap();
    let mixed = [nan[0].clone(), singular[1].clone()];
    let [good_stack, singular, mixed] = [&good, &singular, &mixed].map(|members| {
        let stack = StackedTensor::pack(members).unwrap();
        stack.place(cuda).unwrap()
    });
    let odd = [&nan[0], &nan[1], &overflow].map(|bad| {
        let stack = StackedTensor::pack(&[bad.clone(), good[1].clone()]).unwrap();
        stack.place(cuda).unwrap()
    });
    for round in 0..2 {
        let before = cuda_transfer_stats().solver_calls;
        let inverse = good_stack.inv(cuda, rows, cols).unwrap();
        let inverted = cuda_transfer_stats().solver_calls;
        let unit = good_stack.solve(cuda, rows, cols, &good_stack, rows, cols);
        let solved = cuda_transfer_stats().solver_calls;
        // Two calls for the batch, and two for each member of order 128.
        assert_eq!([inverted - before, solved - inverted], [6, 6]);
        let exp = good_stack.exp(cuda, rows, cols).unwrap();
        let [inverse, unit, exp] = [inverse, unit.unwrap(), exp].map(|x| x.place(engine).unwrap());
        for (i, t) in good.iter().enumerate() {
            let what = format!("round {round} member {i}");
            let x = inverse.member(engine, i).unwrap();
            product(engine, &what, t, &x, &one);
            let x = unit.member(engine, i).unwrap();
            close(engine, &what, &x, &one);
            let x = exp.member(engine, i).unwrap();
            let expected = t.exp(engine, rows, cols).unwrap();
            close(engine, &what, &x, &expected);
        }

        let rejected = Some(BatchError::MemberRejected {
            members: vec![(0, MemberFault::Singular), (1, MemberFault::Singular)],
        });
        assert_eq!(singular.inv(cuda, rows, cols).err(), rejected);
        let refused = singular.solve(cuda, rows, cols, &good_stack, rows, cols);
        assert_eq!(refused.err(), rejected);

        let rejected = Some(BatchError::MemberRejected {
            members: vec![(1, MemberFault::Singular)],
        });
        assert_eq!(mixed.inv(cuda, rows, cols).err(), rejected);
        let refused = mixed.solve(cuda, rows, cols, &good_stack, rows, cols);
        assert_eq!(refused.err(), rejected);

        for (at, stack) in odd.iter().enumerate() {
            let what = format!("round {round} next to {at}");
            let before = cuda_transfer_stats().solver_calls;
            let inverse = stack.inv(cuda, rows, cols).unwrap();
            let solution = stack.solve(cuda, rows, cols, &good_stack, rows, cols);
            let calls = cuda_transfer_stats().solver_calls - before;
            if at < 2 {
                // cuSOLVER gets no matrix with a NaN: two batches of two calls.
                assert_eq!(calls, 8, "{what}");
            }
            let results = [(inverse, &one), (solution.unwrap(), &good[1])];
            for (result, expected) in results {
                let result = result.place(engine).unwrap();
                let bad = result.member(engine, 0).unwrap();
                let nans = bad.dense_data().unwrap().iter().filter(|x| x.is_nan());
                let nans = nans.count();
                assert!(nans == 128 * 128 || at == 2 && nans > 0, "{what}: {nans}");
                let x = result.member(engine, 1).unwrap();
                product(engine, &what, &good[1], &x, expected);
            }
        }
    }
}

/// A lazy adjoint is refused before anything is submitted, and the engine's
/// next call is good.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_inverses_refuse_a_lazy_adjoint() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let (rows, cols): Split = (&[0], &[1]);
    let t = square(engine, [1.0, 2.0, 0.0, 4.0]);
    let one = Tensor::isomorphism(engine, &t.codomain(), &t.codomain()).unwrap();
    let device = t.place(cuda).unwrap();
    let lazy = device.adjoint(cuda).unwrap();
    let before = cuda_transfer_stats();
    let errors = [
        lazy.inv(cuda, rows, cols).err(),
        lazy.solve(cuda, rows, cols, &device, rows, cols).err(),
        device.solve(cuda, rows, cols, &lazy, rows, cols).err(),
    ];
    assert_eq!(cuda_transfer_stats(), before);
    for error in errors {
        assert!(
            matches!(error, Some(Error::UnsupportedOnDevice(_))),
            "{error:?}"
        );
    }
    let inverse = device.inv(cuda, rows, cols).unwrap();
    let inverse = inverse.place(engine).unwrap();
    product(engine, "after a refusal", &t, &inverse, &one);
    let unit = device.solve(cuda, rows, cols, &device, rows, cols);
    let unit = unit.unwrap().place(engine).unwrap();
    close(engine, "after a refusal", &unit, &one);
}

/// With the Host's errors, before anything is submitted.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_solve_refuses_what_does_not_fit() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let leg = |n| GradedSpace::new(U1, [(charge(0), n)]).unwrap();
    // The extents of the divisors and right-hand sides, the members of each,
    // and the divisor's rows.
    let cases = [
        ([2, 2, 3, 1], [1, 1], [0]),
        ([2, 3, 2, 1], [1, 1], [0]),
        ([2, 2, 2, 1], [1, 1], [1]),
        ([2, 2, 2, 1], [2, 1], [0]),
    ];
    for ([m, n, k, l], [many, single], rows) in cases {
        let [a, b] = [[m, n], [k, l]].map(|[m, n]| {
            Tensor::<_, f64>::rand_with_seed(engine, [&leg(m)], [&leg(n)], 1).unwrap()
        });
        let [a_stack, b_stack] = [(&a, many), (&b, single)]
            .map(|(t, count)| StackedTensor::pack(&vec![t.clone(); count]).unwrap());
        let [a_device, b_device] = [&a, &b].map(|t| t.place(cuda).unwrap());
        let [a_stack_device, b_stack_device] =
            [&a_stack, &b_stack].map(|stack| stack.place(cuda).unwrap());
        let before = cuda_transfer_stats();
        if many == single {
            let expected = a.solve(engine, &rows, &[1], &b, &[0], &[1]).err();
            let actual = a_device.solve(cuda, &rows, &[1], &b_device, &[0], &[1]);
            assert!(expected.is_some());
            assert_eq!(actual.err(), expected);
        }
        let expected = a_stack.solve(engine, &rows, &[1], &b_stack, &[0], &[1]);
        let actual = a_stack_device.solve(cuda, &rows, &[1], &b_stack_device, &[0], &[1]);
        let expected = expected.err();
        assert!(expected.is_some());
        assert_eq!(actual.err(), expected);
        assert_eq!(cuda_transfer_stats(), before);
    }
}

/// The refusals of the tensor form, and different member counts.
#[test]
fn stacked_solve_refuses_what_does_not_fit() {
    use symtn::sector::{ZNIrrep, ZN};
    let engine = &mut CpuEngine::serial();
    let split: Split = (&[0], &[1]);
    let mut check = |case: &str, legs: [usize; 4]| {
        let leg = |n| GradedSpace::new(U1, [(charge(0), n)]).unwrap();
        let [a, b] = [[legs[0], legs[1]], [legs[2], legs[3]]].map(|[m, n]| {
            Tensor::<_, f64>::rand_with_seed(engine, [&leg(m)], [&leg(n)], 1).unwrap()
        });
        let own = a.solve(engine, split.0, split.1, &b, split.0, split.1);
        let [a, b] = [a, b].map(|t| StackedTensor::pack(&[t]).unwrap());
        let stacked = a.solve(engine, split.0, split.1, &b, split.0, split.1);
        assert_eq!(
            stacked.err(),
            Some(BatchError::Operation(own.err().unwrap())),
            "{case}"
        );
    };
    check("codomains", [2, 2, 3, 1]);
    check("divisor", [2, 3, 2, 1]);

    let one = square(engine, [1.0, 0.0, 0.0, 1.0]);
    let single = StackedTensor::pack(std::slice::from_ref(&one)).unwrap();
    let pair = StackedTensor::pack(&[one.clone(), one]).unwrap();
    let error = pair.solve(engine, split.0, split.1, &single, split.0, split.1);
    assert!(matches!(
        error,
        Err(BatchError::Operation(Error::InvalidArgument(_)))
    ));

    let [a, b] = [2, 3].map(|order| {
        let rule = ZN::new(order).unwrap();
        let leg = GradedSpace::new(rule, [(ZNIrrep::new(0, order).unwrap(), 1)]).unwrap();
        let t: Tensor<_, f64> = Tensor::isomorphism(engine, [&leg], [&leg]).unwrap();
        StackedTensor::pack(&[t]).unwrap()
    });
    let error = a.solve(engine, split.0, split.1, &b, split.0, split.1);
    assert_eq!(
        error.err(),
        Some(BatchError::Operation(Error::RuleMismatch))
    );
}

/// Hermitian members take the spectral route and the others scaling and
/// squaring, as each does alone, and every result stands in its member's
/// place: `exp [0 x; x 0] = [cosh x, sinh x; sinh x, cosh x]` and
/// `exp [0 x; 0 0] = [1 x; 0 1]`.
#[test]
fn stacked_exp_of_hermitian_and_other_members() {
    let engine = &mut CpuEngine::serial();
    let split: Split = (&[0], &[1]);
    let xs = [0.5, 1.0, 1.5, 2.0, 2.5];
    let lower = [true, false, false, true, true];
    let members: Vec<_> = xs
        .iter()
        .zip(lower)
        .map(|(&x, hermitian)| square(engine, [0.0, x, if hermitian { x } else { 0.0 }, 0.0]))
        .collect();
    let stack = StackedTensor::pack(&members).unwrap();
    let exp = stack.exp(engine, split.0, split.1).unwrap();
    for (i, (t, (x, hermitian))) in members.iter().zip(xs.into_iter().zip(lower)).enumerate() {
        let own = t.exp(engine, split.0, split.1).unwrap();
        let actual = exp.member(engine, i).unwrap();
        assert_eq!(actual.dense_data().unwrap(), own.dense_data().unwrap());
        let image = match hermitian {
            true => [x.cosh(), x.sinh(), x.sinh(), x.cosh()],
            false => [1.0, x, 0.0, 1.0],
        };
        let expected = square(engine, image);
        for (sector, block) in sector_matrices!(engine, &actual) {
            if sector == U1Irrep::new(1).unwrap() {
                assert!((block.at(0, 0).re - 1.0_f64.exp()).abs() < 1e-12);
                continue;
            }
            let expected = sector_matrices!(engine, &expected);
            let (_, expected) = expected.iter().find(|(s, _)| *s == sector).unwrap();
            for (row, col) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let error = (block.at(row, col) - expected.at(row, col)).norm();
                assert!(error < 1e-12, "member {i} ({row}, {col}): {error:e}");
            }
        }
    }

    let members_overflow = overflowing(engine);
    let stack = StackedTensor::pack(&members_overflow).unwrap();
    let exp = stack.exp(engine, split.0, split.1).unwrap();
    overflow_stays_in_its_block(engine, &members_overflow, &exp);

    // A member that is not finite is refused as it is alone, whatever the
    // others are.
    for bad in [[f64::INFINITY, 0.0, 0.0, 1.0], [f64::NAN, 1.0, 0.0, 1.0]] {
        let bad = square(engine, bad);
        let own = bad.exp(engine, split.0, split.1).err().unwrap();
        let stack = StackedTensor::pack(&[members[0].clone(), bad, members[1].clone()]);
        let error = stack.unwrap().exp(engine, split.0, split.1).err();
        assert_eq!(error, Some(BatchError::Operation(own)));
    }
}

/// Members whose exponential overflows in the block of charge 0, between two
/// whose does not.
fn overflowing(engine: &mut CpuEngine) -> [Tensor<U1, f64>; 5] {
    [
        [0.1, 0.2, 0.3, 0.4],
        [800.0, 1.0, 0.0, 1.0],
        [2000.0, 1.0, 0.0, 1.0],
        [800.0, 1.0, 1.0, 800.0],
        [0.0, 0.5, 0.5, 0.0],
    ]
    .map(|block| square(engine, block))
}

/// An overflow reaches no other block and no other member of `exp`.
fn overflow_stays_in_its_block(
    engine: &mut CpuEngine,
    members: &[Tensor<U1, f64>; 5],
    exp: &StackedTensor<U1, f64>,
) {
    for (i, t) in members.iter().enumerate() {
        let what = format!("overflow, member {i}");
        let actual = exp.member(engine, i).unwrap();
        if [0, 4].contains(&i) {
            let expected = t.exp(engine, &[0], &[1]).unwrap();
            close(engine, &what, &actual, &expected);
            continue;
        }
        let (overflowed, other) = actual.dense_data().unwrap().split_at(4);
        assert!(overflowed.iter().any(|x| !x.is_finite()), "{what}");
        assert!((other[0] - 1.0_f64.exp()).abs() < 1e-12, "{what}");
    }
}

/// By entry, because the squares of the largest can overflow in a norm. An
/// eigenvalue of 710 is exact to some `710 eps`, and so is the logarithm of the
/// entries of its exponential.
#[cfg(feature = "cuda")]
fn near(what: &str, actual: &Tensor<U1, f64>, expected: &Tensor<U1, f64>) {
    let [actual, expected] = [actual, expected].map(|t| t.dense_data().unwrap());
    let largest = expected.iter().fold(0.0_f64, |max, x| max.max(x.abs()));
    for (x, y) in actual.iter().zip(expected) {
        assert!((x - y).abs() <= 1e-11 * largest, "{what}: {x:e} {y:e}");
    }
}

/// Two blocks of order 2, `[a b; c d]` each, of charges 0 and 1.
fn two_squares(engine: &mut CpuEngine, blocks: [[f64; 4]; 2]) -> Tensor<U1, f64> {
    let leg = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 2)]).unwrap();
    Tensor::from_subblock_fn(engine, [&leg], [&leg], |trees, at| {
        let block = usize::from(*trees.coupled() == U1Irrep::new(1).unwrap());
        blocks[block][2 * at[0] + at[1]]
    })
    .unwrap()
}

/// Blocks of one member, and members of one stack, that differ in their
/// squarings, with an odd and an even largest count. The balancing changes none
/// of them, so the transfers and solver calls are those of the largest count.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_exp_of_blocks_with_different_squarings() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let (rows, cols): Split = (&[0], &[1]);
    // `[1 x; -x 1]` has the 1-norm `1 + x`, and `s` is the least count with
    // `(1 + x) / 2^s <= 5.37`: 1 for 9, 2 for 21, 3 for 41.
    let turn = |x: f64| [1.0, x, -x, 1.0];
    let [none, one, two, three] = [[0.1, 0.2, 0.3, 0.4], turn(8.0), turn(20.0), turn(40.0)];
    let members = [[one, two], [none, two], [three, one]].map(|blocks| two_squares(engine, blocks));
    for route_to_kernel in [true, false] {
        route(cuda, route_to_kernel);
        for (count, squarings) in [(1, 2), (2, 2), (3, 3)] {
            let stack = StackedTensor::pack(&members[..count]).unwrap();
            let stack = stack.place(cuda).unwrap();
            let before = cuda_transfer_stats();
            let exp = stack.exp(cuda, rows, cols).unwrap();
            let after = cuda_transfer_stats();
            let exp = exp.place(engine).unwrap();
            for (i, t) in members[..count].iter().enumerate() {
                let expected = t.exp(engine, rows, cols).unwrap();
                let what = format!("{route_to_kernel} member {i} of {count}");
                near(&what, &exp.member(engine, i).unwrap(), &expected);
            }
            // A product on the grouped route uploads its job table.
            let products = if route_to_kernel { 6 + squarings } else { 0 };
            let calls = [
                after.h2d_calls - before.h2d_calls,
                after.d2h_calls - before.d2h_calls,
                after.solver_calls - before.solver_calls,
            ];
            assert_eq!(calls, [6 + products, 3, 2], "{route_to_kernel} {count}");
        }
        for (i, t) in members.iter().enumerate() {
            let expected = t.exp(engine, rows, cols).unwrap();
            let actual = t.place(cuda).unwrap().exp(cuda, rows, cols).unwrap();
            let actual = actual.place(engine).unwrap();
            near(&format!("tensor {i}"), &actual, &expected);
        }
    }
}

/// Members with a non-finite entry, a 1-norm that overflows or both, one of
/// them last, and whether each has a non-finite entry.
fn exp_faults(engine: &mut CpuEngine) -> [(Tensor<U1, f64>, bool); 3] {
    let (zero, nan) = ([0.0; 4], [f64::NAN, 1.0, 0.0, 1.0]);
    let over = [f64::MAX, f64::MAX / 2.0, 0.0, f64::MAX];
    [
        ([over, nan], true),
        ([over, zero], false),
        ([nan, zero], true),
    ]
    .map(|(blocks, nonfinite)| (two_squares(engine, blocks), nonfinite))
}

/// A tensor or stack with both faults, in any order, is refused for its
/// non-finite entry.
#[test]
fn exp_names_a_non_finite_entry_before_an_overflow() {
    let engine = &mut CpuEngine::serial();
    let (rows, cols): Split = (&[0], &[1]);
    let faults = exp_faults(engine);
    let [_, over, nonfinite] = faults
        .each_ref()
        .map(|(t, _)| t.exp(engine, rows, cols).err().unwrap());
    assert_ne!(over, nonfinite);
    for (t, has_nonfinite) in &faults {
        let expected = if *has_nonfinite { &nonfinite } else { &over };
        assert_eq!(t.exp(engine, rows, cols).err().as_ref(), Some(expected));
    }
    for [first, second] in [[1, 2], [2, 1]] {
        let stack = [&faults[first].0, &faults[second].0].map(Clone::clone);
        let stack = StackedTensor::pack(&stack).unwrap();
        let expected = BatchError::Operation(nonfinite.clone());
        assert_eq!(stack.exp(engine, rows, cols).err(), Some(expected));
    }
}

/// The device gives the error of the Host for a tensor and for a stack.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_exp_reports_the_fault_of_the_host() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let (rows, cols): Split = (&[0], &[1]);
    let [over_nan, over, nan] = exp_faults(engine).map(|(t, _)| t);
    for t in [&over_nan, &over, &nan] {
        let expected = t.exp(engine, rows, cols).err();
        assert!(expected.is_some());
        let actual = t.place(cuda).unwrap().exp(cuda, rows, cols);
        assert_eq!(actual.err(), expected);
    }
    for members in [[over.clone(), nan.clone()], [nan, over]] {
        let stack = StackedTensor::pack(&members).unwrap();
        let expected = stack.exp(engine, rows, cols).err();
        assert!(expected.is_some());
        let actual = stack.place(cuda).unwrap().exp(cuda, rows, cols);
        assert_eq!(actual.err(), expected);
    }
}

/// On the device every member takes the Host's algorithm and stands in its
/// place: Hermitian blocks, and blocks whose balancing is an exchange, a
/// scaling or nothing, with different squarings. Members of these kinds change
/// no number of transfers or solver calls, a refused call leaves the engine
/// usable, and repeated calls allocate no more.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_exp_of_hermitian_and_other_members() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let (rows, cols): Split = (&[0], &[1]);
    let blocks = [
        [0.0, 0.5, 0.5, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [0.0, 1e16, 1e-16, 0.0],
        [355.0, 355.0, 355.0, 355.0],
        [1.0, 20.0, -20.0, 1.0],
        [0.1, 0.2, 0.3, 0.4],
    ];
    let members = blocks.map(|block| square(engine, block));
    for route_to_kernel in [true, false] {
        route(cuda, route_to_kernel);
        let counts = [1, 3].map(|copies| {
            let members = vec![members.clone(); copies].concat();
            let stack = StackedTensor::pack(&members).unwrap();
            let stack = stack.place(cuda).unwrap();
            let calls: Vec<_> = (0..3)
                .map(|round| {
                    let before = cuda_transfer_stats();
                    let exp = stack.exp(cuda, rows, cols).unwrap();
                    let after = cuda_transfer_stats();
                    let exp = exp.place(engine).unwrap();
                    for (i, t) in members.iter().enumerate() {
                        let what = format!("{route_to_kernel} round {round} member {i}");
                        let expected = t.exp(engine, rows, cols).unwrap();
                        let actual = exp.member(engine, i).unwrap();
                        near(&what, &actual, &expected);
                    }

                    let bad = square(engine, [f64::NAN, 1.0, 0.0, 1.0]);
                    let expected = bad.exp(engine, rows, cols).err();
                    assert!(expected.is_some());
                    let device = bad.place(cuda).unwrap();
                    assert_eq!(device.exp(cuda, rows, cols).err(), expected);
                    let bad = StackedTensor::pack(&[members[0].clone(), bad]).unwrap();
                    let error = bad.place(cuda).unwrap().exp(cuda, rows, cols).err();
                    assert_eq!(error, expected.map(BatchError::Operation));
                    [
                        after.device_allocs - before.device_allocs,
                        after.d2h_calls - before.d2h_calls,
                        after.h2d_calls - before.h2d_calls,
                        after.solver_calls - before.solver_calls,
                        after.small_factor_launches - before.small_factor_launches,
                    ]
                })
                .collect();
            assert_eq!(calls[1], calls[2], "{route_to_kernel}: a warm call");
            calls[2]
        });
        assert_eq!(counts[0], counts[1], "{route_to_kernel}: submissions");
    }
    for (i, t) in members.iter().enumerate() {
        let expected = t.exp(engine, rows, cols).unwrap();
        let actual = t.place(cuda).unwrap().exp(cuda, rows, cols).unwrap();
        let actual = actual.place(engine).unwrap();
        near(&format!("tensor {i}"), &actual, &expected);
    }
    let members = overflowing(engine);
    let stack = StackedTensor::pack(&members).unwrap();
    let exp = stack.place(cuda).unwrap().exp(cuda, rows, cols).unwrap();
    let exp = exp.place(engine).unwrap();
    overflow_stays_in_its_block(engine, &members, &exp);
}

#[test]
fn stacked_spectra() {
    for_each_group!(check_spectra);
}

/// `$vals` on the device of a tensor and of stacks, on both routes: the Host's
/// values to rounding, a member's own bits where the kernels solve, and at most
/// one download beside the one of the admission. The member count changes no
/// number of transfers, kernel launches or solver calls.
#[cfg(feature = "cuda")]
macro_rules! check_cuda_values {
    ($cuda:ident, $what:ident, $members:ident, $vals:ident $(, $arg:expr)?) => {{
        let engine = &mut CpuEngine::serial();
        let (rows, cols) = split(&$members[0]);
        for kernel in [true, false] {
            route($cuda, kernel);
            let counts = [1, $members.len()].map(|count| {
                let what = format!("{} {} of {count}, {kernel}", stringify!($vals), $what);
                let stack = StackedTensor::pack(&$members[..count]).unwrap();
                let host = stack.$vals(engine, &rows, &cols $(, $arg)?).unwrap();
                let stack = stack.place($cuda).unwrap();
                let before = cuda_transfer_stats();
                let spectra = stack.$vals($cuda, &rows, &cols $(, $arg)?).unwrap();
                let after = cuda_transfer_stats();
                assert_eq!(spectra.len(), host.len(), "{what}: sectors");
                for (actual, expected) in spectra.iter().zip(&host) {
                    assert!(actual.sector == expected.sector, "{what}: sector");
                    assert_eq!(actual.values.len(), expected.values.len(), "{what}: length");
                    for (actual, expected) in actual.values.iter().zip(&expected.values) {
                        assert!((actual - expected).abs() < 1e-10, "{what}: {actual} {expected}");
                    }
                }
                for (i, t) in $members[..count].iter().enumerate().filter(|_| kernel) {
                    let t = t.place($cuda).unwrap();
                    let own = t.$vals($cuda, &rows, &cols $(, $arg)?).unwrap();
                    for (all, own) in spectra.iter().zip(&own) {
                        let n = own.values.len();
                        assert!(all.values[i * n..][..n] == own.values, "{what} member {i}: bits");
                    }
                }
                let downloads = after.d2h_calls - before.d2h_calls;
                assert!(downloads <= 2, "{what}: {downloads} downloads");
                [
                    downloads,
                    after.h2d_calls - before.h2d_calls,
                    after.device_allocs - before.device_allocs,
                    after.solver_calls - before.solver_calls,
                    after.copy_calls - before.copy_calls,
                    after.small_factor_launches - before.small_factor_launches,
                ]
            });
            assert_eq!(counts[0], counts[1], "{} {}: submissions", stringify!($vals), $what);
        }
    }};
}

#[cfg(feature = "cuda")]
fn check_cuda_spectra<R: Rule, D: Scalar>(
    cuda: &mut CudaEngine,
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    check_cuda_values!(cuda, what, members, svd_vals);
    if hermitian {
        check_cuda_values!(cuda, what, members, eigh_vals, HermitianTol::DEFAULT);
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_spectra() {
    let cuda = &mut crate::common::cuda_engine();
    for_each_group!(check_cuda_spectra, cuda);
}

/// A call refused by the admission, or after its solves, returns the Host's
/// error and changes no later result of the engine.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_spectra_after_refused_calls() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let good = square(engine, [2.0, 1.0, 1.0, 2.0]);
    let skew = square(engine, [2.0, 1.0, 0.0, 2.0]);
    let nan = square(engine, [f64::NAN, 1.0, 1.0, 2.0]);
    // Finite and Hermitian, with an eigenvalue that overflows.
    let huge = square(engine, [f64::MAX / 1.5; 4]);
    let (rows, cols, tol): (&[usize], &[usize], _) = (&[0], &[1], HermitianTol::DEFAULT);
    let not_hermitian = MemberFault::NotHermitian;
    let refused = [
        (
            vec![&good, &skew, &nan],
            vec![(1, not_hermitian), (2, not_hermitian)],
        ),
        (
            vec![&good, &huge],
            vec![(1, MemberFault::NonFiniteEigenvalue)],
        ),
    ];
    let device = good.place(cuda).unwrap();
    for kernel in [true, false] {
        route(cuda, kernel);
        let eigenvalues = device.eigh_vals(cuda, rows, cols, tol).unwrap();
        let singular_values = device.svd_vals(cuda, rows, cols).unwrap();
        for (members, faults) in &refused {
            let members: Vec<_> = members.iter().map(|&t| t.clone()).collect();
            let stack = StackedTensor::pack(&members).unwrap();
            let stack = stack.place(cuda).unwrap();
            let expected = Some(BatchError::MemberRejected {
                members: faults.clone(),
            });
            assert_eq!(stack.eigh_vals(cuda, rows, cols, tol).err(), expected);
            let again = device.eigh_vals(cuda, rows, cols, tol).unwrap();
            assert!(again == eigenvalues, "{kernel}: after {faults:?}");
        }
        for t in [&skew, &nan] {
            let expected = t.eigh_vals(engine, rows, cols, tol).err();
            let actual = t.place(cuda).unwrap().eigh_vals(cuda, rows, cols, tol);
            assert!(expected.is_some());
            assert_eq!(actual.err(), expected);
            let again = device.eigh_vals(cuda, rows, cols, tol).unwrap();
            assert!(again == eigenvalues, "{kernel}");
        }
        let expected = nan.svd_vals(engine, rows, cols).err().unwrap();
        let actual = nan.place(cuda).unwrap().svd_vals(cuda, rows, cols);
        assert_eq!(actual.err().as_ref(), Some(&expected));
        let stack = StackedTensor::pack(&[good.clone(), nan.clone()]).unwrap();
        let actual = stack.place(cuda).unwrap().svd_vals(cuda, rows, cols);
        assert_eq!(actual.err(), Some(BatchError::Operation(expected)));
        let again = device.svd_vals(cuda, rows, cols).unwrap();
        assert!(again == singular_values, "{kernel}");
    }
}

/// On the sm_80 prices the member count routes a block: of order 64, one QR
/// is the provider's and a stack of 16 the kernel's.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_stack_routes_by_its_member_count() {
    let cuda = &mut crate::common::cuda_engine();
    // The prices of `f64`.
    set_cuda_small_factor_costs(cuda, Some(CudaSmallFactorCosts::SM80_QR[1]));
    let engine = &mut CpuEngine::serial();
    let leg = GradedSpace::new(U1, [(charge(0), 64)]).unwrap();
    let members: Vec<Tensor<_, f64>> = (1..=16)
        .map(|seed| Tensor::rand_with_seed(engine, [&leg], [&leg], seed).unwrap())
        .collect();
    let calls = [1, 16].map(|count| {
        let stack = StackedTensor::pack(&members[..count]).unwrap();
        let stack = stack.place(cuda).unwrap();
        let before = cuda_transfer_stats();
        stack.qr_compact(cuda, &[0], &[1]).unwrap();
        let after = cuda_transfer_stats();
        (
            after.solver_calls - before.solver_calls,
            after.small_factor_launches - before.small_factor_launches,
        )
    });
    assert_eq!(calls, [(1, 0), (0, 1)], "(solver calls, kernel launches)");
}

#[cfg(feature = "cuda")]
fn check_cuda_laws<R: Rule, D: Scalar>(
    cuda: &mut CudaEngine,
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    let engine = &mut CpuEngine::serial();
    let (rows, cols) = split(&members[0]);
    for kernel in [true, false] {
        route(cuda, kernel);
        for row in table::<R, D>() {
            let Some(tensor) = row.cuda_tensor else {
                continue;
            };
            if !defined(row.on, hermitian, &members[0]) {
                continue;
            }
            let factors = tensor(engine, cuda, &members[0], (&rows, &cols)).unwrap();
            (row.law)(
                engine,
                &format!("{} {what}", row.name),
                &members[0],
                &factors,
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_tensor_laws() {
    let cuda = &mut crate::common::cuda_engine();
    for_each_group!(check_cuda_laws, cuda);
}

/// Every member meets the laws; where the kernels solve, it is also the device
/// tensor's result. An inverse and an exponential take cuBLAS's batched LU on
/// both routes, which promises no equal bits for different batches: they are the
/// tensor's to rounding. But for the exponential, whose members can differ in
/// their squarings, the member count changes no number of transfers, launches
/// or calls there, nor for a compact QR or LQ, an SVD, a polar decomposition or
/// a pseudo-inverse solved per block. The products of the last two follow the
/// route.
#[cfg(feature = "cuda")]
fn check_cuda_members<R: Rule, D: Scalar>(
    cuda: &mut CudaEngine,
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    let engine = &mut CpuEngine::serial();
    let (rows, cols) = split(&members[0]);
    for row in table::<R, D>() {
        let (Some(tensor), Some(stack)) = (row.cuda_tensor, row.cuda_stack) else {
            continue;
        };
        if !defined(row.on, hermitian, &members[0]) {
            continue;
        }
        for (kernel, many) in [(true, members.len()), (false, 3)] {
            route(cuda, kernel);
            // The engine's scratch, which an inverse uses, grows here.
            let packed = StackedTensor::pack(&members[..many]).unwrap();
            let _ = stack(engine, cuda, &packed, (&rows, &cols)).unwrap();
            let counts = [1, many].map(|count| {
                let packed = StackedTensor::pack(&members[..count]).unwrap();
                let before = cuda_transfer_stats();
                let factors = stack(engine, cuda, &packed, (&rows, &cols)).unwrap();
                let after = cuda_transfer_stats();
                for (i, (actual, t)) in factors.iter().zip(members).enumerate() {
                    let what = format!("{} {what} member {i} of {count}", row.name);
                    (row.law)(engine, &what, t, actual);
                    let rounded = matches!(row.name, "inv" | "exp");
                    if !kernel && !rounded {
                        continue;
                    }
                    let expected = tensor(engine, cuda, t, (&rows, &cols)).unwrap();
                    for (actual, expected) in actual.iter().zip(&expected) {
                        if rounded {
                            close(engine, &what, actual, expected);
                            continue;
                        }
                        let (actual, expected) = (actual.dense_data(), expected.dense_data());
                        assert!(actual.unwrap() == expected.unwrap(), "{what}: bits");
                    }
                }
                let grouped = after.grouped_gemm_launches - before.grouped_gemm_launches;
                let individual = after.gemm_calls - before.gemm_calls;
                if matches!(row.name, "left_polar" | "right_polar" | "pinv") {
                    let other = if kernel { individual } else { grouped };
                    assert_eq!(other, 0, "{} {what}: products off the route", row.name);
                }
                [
                    after.h2d_calls - before.h2d_calls,
                    after.d2h_calls - before.d2h_calls,
                    after.device_allocs - before.device_allocs,
                    after.solver_calls - before.solver_calls,
                    after.copy_calls - before.copy_calls,
                    after.move_launches - before.move_launches,
                    after.small_factor_launches - before.small_factor_launches,
                    grouped,
                    individual,
                    after.gauge_ops - before.gauge_ops,
                ]
            });
            let batched = [
                "qr_compact",
                "lq_compact",
                "svd_compact",
                "svd_full",
                "left_polar",
                "right_polar",
                "pinv",
                "inv",
            ];
            if (kernel && row.name != "exp") || batched.contains(&row.name) {
                assert_eq!(counts[0], counts[1], "{} {what}: submissions", row.name);
            }
        }
    }
}

/// Every member on the common bond is its own truncated SVD to that space,
/// and discards no more than under its own decision. `$cx` runs the SVDs of
/// what `$to` places there, and `$home` brings a factor back.
macro_rules! check_common_bond {
    ($what:ident, $members:expr, $engine:ident, $cx:ident, |$x:ident| $to:expr, |$y:ident| $home:expr) => {{
        let members = $members;
        let (rows, cols) = split(&members[0]);
        let stack = StackedTensor::pack(members).unwrap();
        let stack = {
            let $x = &stack;
            $to
        };
        let truncations = [
            Truncation::rank(3),
            Truncation::relative_error(0.5),
            Truncation::rank(0),
        ];
        for truncation in truncations {
            let (Svd { u, s, vh }, kept) = stack.svd_trunc($cx, &rows, &cols, &truncation).unwrap();
            let [u, vh] = [u, vh].map(|$y| $home);
            let s = {
                let $y = s;
                $home
            };
            let bond = Truncation::space(kept.selection.subspace().truncspace());
            for (i, t) in members.iter().enumerate() {
                let what = format!("{} {truncation:?} member {i}", $what);
                let t = {
                    let $x = t;
                    $to
                };
                let (expected, on_bond) = t.svd_trunc($cx, &rows, &cols, &bond).unwrap();
                let (_, alone) = t.svd_trunc($cx, &rows, &cols, &truncation).unwrap();
                assert_eq!(kept.errors[i], on_bond.error, "{what}");
                assert!(kept.errors[i] <= alone.error, "{what}");
                assert!(
                    kept.members[i].subspace() == alone.selection.subspace(),
                    "{what}"
                );

                let s = s.member($engine, i).unwrap();
                let s = D::spectrum($engine, s).unwrap();
                let actual = [
                    u.member($engine, i).unwrap(),
                    s,
                    vh.member($engine, i).unwrap(),
                ];
                let [expected_u, expected_vh] = [expected.u, expected.vh].map(|$y| $home);
                let s = {
                    let $y = expected.s;
                    $home
                };
                let s = s.materialize($engine).unwrap();
                let s = D::spectrum($engine, s).unwrap();
                for (actual, expected) in actual.iter().zip([&expected_u, &s, &expected_vh]) {
                    assert!(
                        actual.structure_signature() == expected.structure_signature(),
                        "{what}: space"
                    );
                    assert!(
                        actual.dense_data().unwrap() == expected.dense_data().unwrap(),
                        "{what}: bits"
                    );
                }
            }
        }
    }};
}

fn check_host_common_bond<R: Rule, D: Scalar>(what: &str, _: bool, members: &[Tensor<R, D>]) {
    let (engine, cx) = (&mut CpuEngine::serial(), &mut CpuEngine::serial());
    check_common_bond!(what, members, engine, cx, |x| x, |x| x);
}

/// The kernels solve, so a member's bits do not depend on the others. The
/// member count changes no number of transfers or launches.
#[cfg(feature = "cuda")]
fn check_cuda_common_bond<R: Rule, D: Scalar>(
    cuda: &mut CudaEngine,
    what: &str,
    _: bool,
    members: &[Tensor<R, D>],
) {
    let engine = &mut CpuEngine::serial();
    set_cuda_small_factor_costs(cuda, Some(CudaSmallFactorCosts::ALL_KERNEL));
    check_common_bond!(
        what,
        members,
        engine,
        cuda,
        |x| x.place(cuda).unwrap(),
        |x| x.place(engine).unwrap()
    );

    let (rows, cols) = split(&members[0]);
    let counts = [1, members.len()].map(|count| {
        let packed = StackedTensor::pack(&members[..count]).unwrap();
        let packed = packed.place(cuda).unwrap();
        let before = cuda_transfer_stats();
        let _ = packed
            .svd_trunc(cuda, &rows, &cols, &Truncation::rank(3))
            .unwrap();
        let after = cuda_transfer_stats();
        [
            after.h2d_calls - before.h2d_calls,
            after.d2h_calls - before.d2h_calls,
            after.device_allocs - before.device_allocs,
            after.move_launches - before.move_launches,
            after.small_factor_launches - before.small_factor_launches,
        ]
    });
    assert_eq!(counts[0], counts[1], "svd_trunc {what}: submissions");
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_stacked_svd_trunc_members() {
    let cuda = &mut crate::common::cuda_engine();
    for_each_group!(check_cuda_common_bond, cuda);
}

/// The kept `(sector, position)` states of a selection.
fn states<R: Rule>(selection: &LegSelection<R>) -> Vec<(<R as SectorCodec>::Sector, usize)> {
    let mut states = Vec::new();
    for sector in selection.subspace().sectors().unwrap() {
        let positions = selection.positions(sector.clone()).unwrap();
        states.extend(positions.into_iter().map(|at| (sector.clone(), at)));
    }
    states
}

/// The common bond of a truncated stacked eigendecomposition has exactly the
/// states that some member keeps alone; on it a member is its own full
/// decomposition cut there, and its error is the norm of its discarded
/// eigenvalues.
macro_rules! check_common_eigen_bond {
    ($what:ident, $members:expr, $engine:ident, $cx:ident, $full:ident, $trunc:ident($($tol:expr)?), |$x:ident| $to:expr, |$y:ident| $home:expr) => {{
        let members = $members;
        let (rows, cols) = split(&members[0]);
        let stack = StackedTensor::pack(members).unwrap();
        let stack = {
            let $x = &stack;
            $to
        };
        for truncation in [
            Truncation::rank(3),
            Truncation::relative_error(0.5),
            Truncation::rank(0),
        ] {
            let (cut, kept) = stack.$trunc($cx, &rows, &cols, $($tol,)? &truncation).unwrap();
            let d = {
                let $y = cut.d;
                $home
            };
            let v = {
                let $y = cut.v;
                $home
            };
            let common = &kept.selection;
            let mut union: Vec<_> = Vec::new();
            for (i, t) in members.iter().enumerate() {
                let what = format!("{} {} {truncation:?} member {i}", stringify!($trunc), $what);
                let t = {
                    let $x = t;
                    $to
                };
                let (_, alone) = t.$trunc($cx, &rows, &cols, $($tol,)? &truncation).unwrap();
                let own = states(&kept.members[i]);
                assert!(own == states(&alone.selection), "{what}: own states");
                assert!(kept.errors[i] <= alone.error, "{what}: error");
                union.extend(own);

                let full = t.$full($cx, &rows, &cols $(, $tol)?).unwrap();
                let full_d = {
                    let $y = full.d;
                    $home
                };
                let full_v = {
                    let $y = full.v;
                    $home
                };
                let expected_d = full_d
                    .restrict_leg($engine, &[(0, common), (1, common)])
                    .unwrap();
                let expected_v = full_v
                    .restrict_leg($engine, &[(full_v.codomain_rank(), common)])
                    .unwrap();
                let (d, v) = (d.member($engine, i).unwrap(), v.member($engine, i).unwrap());
                assert!(d.domain() == expected_d.domain(), "{what}: bond of d");
                assert!(v.domain() == expected_v.domain(), "{what}: bond of v");
                let same = |a: &[_], b: &[_]| a == b;
                assert!(
                    same(
                        d.materialize($engine).unwrap().dense_data().unwrap(),
                        expected_d.materialize($engine).unwrap().dense_data().unwrap()
                    ),
                    "{what}: d"
                );
                assert!(v.dense_data().unwrap() == expected_v.dense_data().unwrap(), "{what}: v");

                let (all, rest) = (full_d.norm($engine).unwrap(), d.norm($engine).unwrap());
                let error = (all * all - rest * rest - kept.errors[i].powi(2)).abs();
                assert!(error <= 1e-12 * all * all, "{what}: error {error:e}");
            }
            let bond = states(common);
            assert!(
                bond.iter().all(|state| union.contains(state))
                    && union.iter().all(|state| bond.contains(state)),
                "{}: the common bond is the union", $what
            );
        }
    }};
}

#[test]
fn stacked_eigen_trunc_members() {
    fn check<R: Rule, D: Scalar>(what: &str, hermitian: bool, members: &[Tensor<R, D>]) {
        let (engine, cx) = (&mut CpuEngine::serial(), &mut CpuEngine::serial());
        let (tol, members) = (HermitianTol::DEFAULT, &members[..3]);
        if hermitian {
            check_common_eigen_bond!(
                what,
                members,
                engine,
                cx,
                eigh_full,
                eigh_trunc(tol),
                |x| x,
                |x| x
            );
        }
        if defined(Domain::Endomorphism, hermitian, &members[0]) {
            check_common_eigen_bond!(
                what,
                members,
                engine,
                cx,
                eig_full,
                eig_trunc(),
                |x| x,
                |x| x
            );
        }
    }
    for_each_group!(check);
}

/// As for [`check_cuda_common_bond`], a member's bits do not depend on the
/// others where the kernels solve. The general eigendecomposition has its own
/// device gate.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_stacked_eigh_trunc_members() {
    fn check<R: Rule, D: Scalar>(
        cuda: &mut CudaEngine,
        what: &str,
        hermitian: bool,
        members: &[Tensor<R, D>],
    ) {
        if !hermitian {
            return;
        }
        let (engine, home) = (&mut CpuEngine::serial(), &mut CpuEngine::serial());
        set_cuda_small_factor_costs(cuda, Some(CudaSmallFactorCosts::ALL_KERNEL));
        let (tol, members) = (HermitianTol::DEFAULT, &members[..3]);
        check_common_eigen_bond!(
            what,
            members,
            engine,
            cuda,
            eigh_full,
            eigh_trunc(tol),
            |x| x.place(cuda).unwrap(),
            |x| x.place(home).unwrap()
        );
    }
    let cuda = &mut crate::common::cuda_engine();
    for_each_group!(check, cuda);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_stack_members() {
    let cuda = &mut crate::common::cuda_engine();
    for_each_group!(check_cuda_members, cuda);
}

#[test]
fn stacked_svd_trunc_members() {
    for_each_group!(check_host_common_bond);
}

/// Every member decides alone, a tie going to the earlier sector, and the
/// common bond keeps the largest rank in each sector.
#[test]
fn common_bond_of_tied_spectra() {
    let engine = &mut CpuEngine::serial();
    let leg = GradedSpace::new(U1, [(charge(0), 3), (charge(1), 3)]).unwrap();
    let mut diagonal = |values: [[f64; 3]; 2]| -> Tensor<_, f64> {
        Tensor::from_subblock_fn(engine, [&leg], [&leg], |trees, at| {
            let sector = usize::from(*trees.coupled() == U1Irrep::new(1).unwrap());
            if at[0] == at[1] {
                values[sector][at[0]]
            } else {
                0.0
            }
        })
        .unwrap()
    };
    let members = [
        // The second state is a tie of both sectors.
        diagonal([[2.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        // The first two are one of each sector.
        diagonal([[3.0, 1.0, 0.5], [3.0, 1.0, 0.0]]),
        // All of the first sector ties with the last of the second.
        diagonal([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]]),
    ];
    let stack = StackedTensor::pack(&members).unwrap();
    let (_, kept) = stack
        .svd_trunc(engine, &[0], &[1], &Truncation::rank(2))
        .unwrap();
    let states = |zero, one| {
        GradedSpace::new(
            U1,
            [(charge(0), zero), (charge(1), one)]
                .into_iter()
                .filter(|&(_, n)| n > 0),
        )
        .unwrap()
    };
    let own: Vec<_> = kept.members.iter().map(|m| m.subspace().clone()).collect();
    assert_eq!(own, [states(2, 0), states(1, 1), states(2, 0)]);
    assert_eq!(kept.selection.subspace(), &states(2, 1));
    // One state of sector 0 and two of sector 1 are discarded.
    let expected = [3.0, 0.25 + 1.0, 1.0 + 1.0].map(f64::sqrt);
    for (error, expected) in kept.errors.iter().zip(expected) {
        assert!((error - expected).abs() < 1e-14, "{error} {expected}");
    }
}

/// Leg roles other than the current split of a member. Those of four legs keep
/// an endomorphism one: they recouple its trees, but for a Hermitian tensor,
/// which only an exchange within each side keeps Hermitian.
fn moved_split(rank: usize, hermitian: bool) -> (Vec<usize>, Vec<usize>) {
    match rank {
        2 => (vec![1], vec![0]),
        3 => (vec![2, 0], vec![1]),
        _ if hermitian => (vec![1, 0], vec![3, 2]),
        _ => (vec![1, 2], vec![0, 3]),
    }
}

/// On another split than the current one, member `i` is the tensor form's
/// result on member `i`, to rounding, and meets the law of the permuted member.
fn check_moved_members<R: Rule, D: Scalar>(what: &str, hermitian: bool, members: &[Tensor<R, D>]) {
    check_rows_moved(table(), what, hermitian, members);
    check_rows_moved(general_table(), what, hermitian, members);
    check_spectra_and_solve_moved(what, hermitian, members);
}

fn check_rows_moved<R: Rule, D: Scalar, F: Scalar>(
    table: Vec<Row<R, D, F>>,
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    let engine = &mut CpuEngine::serial();
    let (rows, cols) = moved_split(members[0].rank(), hermitian);
    let permuted: Vec<_> = members[..3]
        .iter()
        .map(|t| t.permute(engine, &rows, &cols).unwrap())
        .collect();
    for row in table {
        if !defined(row.on, hermitian, &permuted[0]) {
            continue;
        }
        for count in [1, 3] {
            let packed = StackedTensor::pack(&members[..count]).unwrap();
            let factors = row.stack.unwrap()(engine, &packed, (&rows, &cols)).unwrap();
            assert_eq!(factors.len(), count);
            for (i, factors) in factors.iter().enumerate() {
                let what = format!("{} {what} moved member {i} of {count}", row.name);
                let own = row.tensor.unwrap()(engine, &members[i], (&rows, &cols)).unwrap();
                for (actual, expected) in factors.iter().zip(&own) {
                    close(engine, &what, actual, expected);
                }
                (row.law)(engine, &what, &permuted[i], factors);
            }
        }
    }
}

fn check_spectra_and_solve_moved<R: Rule, D: Scalar>(
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    let engine = &mut CpuEngine::serial();
    let members = &members[..3];
    let (rows, cols) = moved_split(members[0].rank(), hermitian);
    let stack = StackedTensor::pack(members).unwrap();
    macro_rules! same_values {
        ($vals:ident $(, $arg:expr)?) => {
            let spectra = stack.$vals(engine, &rows, &cols $(, $arg)?).unwrap();
            for (i, t) in members.iter().enumerate() {
                let own = t.$vals(engine, &rows, &cols $(, $arg)?).unwrap();
                assert_eq!(spectra.len(), own.len(), "{what}: sectors");
                for (all, own) in spectra.iter().zip(&own) {
                    assert!(all.sector == own.sector, "{what}: sector");
                    let n = own.values.len();
                    for (&value, &own) in all.values[i * n..][..n].iter().zip(&own.values) {
                        let error = (Complex64::from(value) - Complex64::from(own)).norm();
                        assert!(error < 1e-10, "{} {what} member {i}: {error:e}", stringify!($vals));
                    }
                }
            }
        };
    }
    same_values!(svd_vals);

    let permuted: Vec<_> = members
        .iter()
        .map(|t| t.permute(engine, &rows, &cols).unwrap())
        .collect();
    let truncation = Truncation::rank(3);
    let (kept, _) = stack.svd_trunc(engine, &rows, &cols, &truncation).unwrap();
    let current = split(&permuted[0]);
    let (own, _) = StackedTensor::pack(&permuted)
        .unwrap()
        .svd_trunc(engine, &current.0, &current.1, &truncation)
        .unwrap();
    for i in 0..members.len() {
        let what = format!("svd_trunc {what} moved member {i}");
        for (actual, expected) in [(&kept.u, &own.u), (&kept.vh, &own.vh)] {
            let actual = actual.member(engine, i).unwrap();
            let expected = expected.member(engine, i).unwrap();
            close(engine, &what, &actual, &expected);
        }
    }

    if hermitian {
        same_values!(eigh_vals, HermitianTol::DEFAULT);
    }
    if !defined(Domain::Endomorphism, hermitian, &permuted[0]) {
        return;
    }
    same_values!(eig_vals);
    // The right-hand side has its rows last, so both operands move.
    let rhs: Vec<_> = right_hand_sides(engine, &permuted)
        .iter()
        .map(|b| match b.rank() {
            2 => b.permute(engine, &[1], &[0]).unwrap(),
            _ => b.permute(engine, &[2], &[0, 1]).unwrap(),
        })
        .collect();
    let (rhs_rows, rhs_cols): Split = match rhs[0].rank() {
        2 => (&[1], &[0]),
        _ => (&[1, 2], &[0]),
    };
    let b = StackedTensor::pack(&rhs).unwrap();
    let x = stack.solve(engine, &rows, &cols, &b, rhs_rows, rhs_cols);
    let x = x.unwrap();
    for (i, (a, b)) in members.iter().zip(&rhs).enumerate() {
        let what = format!("solve {what} moved member {i}");
        let x = x.member(engine, i).unwrap();
        let own = a.solve(engine, &rows, &cols, b, rhs_rows, rhs_cols);
        close(engine, &what, &x, &own.unwrap());
        let b = b.permute(engine, rhs_rows, rhs_cols).unwrap();
        product(engine, &what, &permuted[i], &x, &b);
    }
}

#[test]
fn stack_members_on_another_split() {
    for_each_group!(check_moved_members);
}

/// As on the Host.
#[cfg(feature = "cuda")]
fn check_cuda_moved_members<R: Rule, D: Scalar>(
    cuda: &mut CudaEngine,
    what: &str,
    hermitian: bool,
    members: &[Tensor<R, D>],
) {
    let engine = &mut CpuEngine::serial();
    let (rows, cols) = moved_split(members[0].rank(), hermitian);
    let permuted: Vec<_> = members[..3]
        .iter()
        .map(|t| t.permute(engine, &rows, &cols).unwrap())
        .collect();
    for row in table::<R, D>() {
        let Some(stack) = row.cuda_stack else {
            continue;
        };
        if !defined(row.on, hermitian, &permuted[0]) {
            continue;
        }
        for count in [1, 3] {
            let what = format!("{} {what} moved, {count} members", row.name);
            let packed = StackedTensor::pack(&members[..count]).unwrap();
            let factors = stack(engine, cuda, &packed, (&rows, &cols)).unwrap();
            assert_eq!(factors.len(), count, "{what}");
            for (factors, t) in factors.iter().zip(&permuted) {
                (row.law)(engine, &what, t, factors);
            }
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_stack_members_on_another_split() {
    // On the device's prices, every recoupling in the kernel or by GEMMs.
    for (_, costs) in crate::common::recoupling_routes(16.0) {
        let cuda = &mut crate::common::routed_cuda_engine(costs);
        for_each_group!(check_cuda_moved_members, cuda);
    }
}

/// Malformed leg roles are the error of the tensor form.
#[test]
fn stack_refuses_malformed_legs_as_a_tensor() {
    let engine = &mut CpuEngine::serial();
    let (v, _) = u1_legs();
    let t: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 1).unwrap();
    let stack = StackedTensor::pack(std::slice::from_ref(&t)).unwrap();
    let (duplicate, out_of_range, missing): (Split, Split, Split) =
        ((&[0], &[0]), (&[0], &[2]), (&[0], &[]));
    for legs in [duplicate, out_of_range, missing] {
        let (rows, cols) = legs;
        let mut results = Vec::new();
        for row in table() {
            let own = row.tensor.unwrap()(engine, &t, legs).err();
            results.push((
                row.name,
                row.stack.unwrap()(engine, &stack, legs).err(),
                own,
            ));
        }
        for row in general_table() {
            let own = row.tensor.unwrap()(engine, &t, legs).err();
            results.push((
                row.name,
                row.stack.unwrap()(engine, &stack, legs).err(),
                own,
            ));
        }
        macro_rules! both {
            ($method:ident($($arg:expr),*)) => {
                results.push((
                    stringify!($method),
                    stack.$method(engine, $($arg),*).err(),
                    t.$method(engine, $($arg),*).err(),
                ))
            };
        }
        both!(svd_vals(rows, cols));
        both!(eig_vals(rows, cols));
        both!(svd_trunc(rows, cols, &Truncation::rank(1)));
        // The leg roles come before the cutoff and the tolerance.
        let malformed = HermitianTol::relative(f64::NAN);
        both!(pinv(rows, cols, f64::NAN));
        both!(eigh_full(rows, cols, malformed));
        both!(eigh_vals(rows, cols, malformed));
        both!(eigh_trunc(rows, cols, malformed, &Truncation::rank(1)));
        both!(eig_trunc(rows, cols, &Truncation::rank(1)));
        for (a, b) in [(legs, (&[0][..], &[1][..])), ((&[0], &[1]), legs)] {
            let actual = stack.solve(engine, a.0, a.1, &stack, b.0, b.1).err();
            let own = t.solve(engine, a.0, a.1, &t, b.0, b.1).err();
            results.push(("solve", actual, own));
        }
        for (name, actual, own) in results {
            assert!(
                matches!(
                    &own,
                    Some(Error::Operation(error))
                        if matches!(**error, OperationError::InvalidPermutation { .. })
                ),
                "{name} {legs:?}: {own:?}"
            );
            assert_eq!(actual, own.map(BatchError::Operation), "{name} {legs:?}");
        }
    }
}

/// The error of the tensor form on the non-finite member. `eigh_full` and
/// `eigh_vals` name the member instead (`stacked_eigh`).
#[test]
fn stack_with_a_non_finite_member_fails_as_that_member() {
    let engine = &mut CpuEngine::serial();
    let (v, _) = u1_legs();
    let t: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 1).unwrap();
    let bad = t.scale(engine, f64::NAN).unwrap();
    let stack = StackedTensor::pack(&[t, bad.clone()]).unwrap();
    let split: Split = (&[0], &[1]);
    let mut cases = Vec::new();
    for row in table()
        .into_iter()
        .filter(|row| row.on != Domain::Hermitian)
    {
        let expected = row.tensor.unwrap()(engine, &bad, split).err();
        let actual = row.stack.unwrap()(engine, &stack, split).err();
        cases.push((row.name, expected, actual));
    }
    for row in general_table() {
        let expected = row.tensor.unwrap()(engine, &bad, split).err();
        let actual = row.stack.unwrap()(engine, &stack, split).err();
        cases.push((row.name, expected, actual));
    }
    let (rows, cols) = split;
    let expected = bad.svd_vals(engine, rows, cols).err();
    let actual = stack.svd_vals(engine, rows, cols).err();
    cases.push(("svd_vals", expected, actual));
    let expected = bad.eig_vals(engine, rows, cols).err();
    let actual = stack.eig_vals(engine, rows, cols).err();
    cases.push(("eig_vals", expected, actual));
    for (name, expected, actual) in cases {
        if name == "inv" {
            // Non-finite entries go through the solve.
            assert_eq!((expected, actual), (None, None));
            continue;
        }
        let expected = expected.unwrap();
        assert!(matches!(expected, Error::Operation(_)), "{name}");
        assert_eq!(actual, Some(BatchError::Operation(expected)), "{name}");
    }
}

/// The refusal of the tensor form, from the spaces alone.
#[test]
fn stacked_polar_refuses_the_other_direction() {
    let engine = &mut CpuEngine::serial();
    let leg = |n| GradedSpace::new(U1, [(charge(0), n)]).unwrap();
    let (split_rows, split_cols) = (&[0], &[1]);
    let mut stack = |rows, cols| {
        let t: Tensor<_, f64> =
            Tensor::rand_with_seed(engine, [&leg(rows)], [&leg(cols)], 1).unwrap();
        StackedTensor::pack(&[t]).unwrap()
    };
    let (wide, tall) = (stack(2, 3), stack(3, 2));
    let left = wide.left_polar(engine, split_rows, split_cols).err();
    let right = tall.right_polar(engine, split_rows, split_cols).err();
    for error in [left, right] {
        assert!(
            matches!(
                error,
                Some(BatchError::Operation(Error::Operation(ref error)))
                    if matches!(**error, OperationError::InvalidArgument { .. })
            ),
            "{error:?}"
        );
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_polar_refuses_the_other_direction_before_any_launch() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let leg = |n| GradedSpace::new(U1, [(charge(0), n)]).unwrap();
    let (split_rows, split_cols) = (&[0], &[1]);
    let mut pair = |rows, cols| {
        let t: Tensor<_, f64> =
            Tensor::rand_with_seed(engine, [&leg(rows)], [&leg(cols)], 1).unwrap();
        let device = t.place(cuda).unwrap();
        (t, device)
    };
    let ((wide, wide_device), (tall, tall_device)) = (pair(2, 3), pair(3, 2));
    let expected = [
        wide.left_polar(engine, split_rows, split_cols).err(),
        tall.right_polar(engine, split_rows, split_cols).err(),
    ];
    let before = symtn::expert::cuda_transfer_stats();
    let actual = [
        wide_device.left_polar(cuda, split_rows, split_cols).err(),
        tall_device.right_polar(cuda, split_rows, split_cols).err(),
    ];
    assert_eq!(symtn::expert::cuda_transfer_stats(), before);
    assert!(expected[0].is_some());
    assert_eq!(actual, expected);
}

/// The leg roles come first, then the cutoff, both before the non-finite
/// payload is read.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_pinv_refuses_its_arguments_in_the_host_order_before_any_launch() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let (v, _) = u1_legs();
    let t: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 1).unwrap();
    let t = t.scale(engine, f64::NAN).unwrap();
    let stack = StackedTensor::pack(std::slice::from_ref(&t)).unwrap();
    let (device, device_stack) = (t.place(cuda).unwrap(), stack.place(cuda).unwrap());
    for (rows, cols, rcond) in [([1], [1], -1.0), ([0], [1], -1.0)] {
        let expected = t.pinv(engine, &rows, &cols, rcond).err();
        let expected_stack = stack.pinv(engine, &rows, &cols, rcond).err();
        let before = cuda_transfer_stats();
        let actual = device.pinv(cuda, &rows, &cols, rcond).err();
        let actual_stack = device_stack.pinv(cuda, &rows, &cols, rcond).err();
        assert_eq!(cuda_transfer_stats(), before);
        assert!(expected.is_some() && expected_stack.is_some());
        assert_eq!((actual, actual_stack), (expected, expected_stack));
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires a real CUDA device"]
fn cuda_refuses_a_non_finite_member_as_the_host_does() {
    let (engine, cuda) = (&mut CpuEngine::serial(), &mut crate::common::cuda_engine());
    let (v, _) = u1_legs();
    let t: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 1).unwrap();
    let bad = t.scale(engine, f64::NAN).unwrap();
    let stack = StackedTensor::pack(&[t, bad.clone()]).unwrap();
    let split: Split = (&[0], &[1]);
    for row in table()
        .into_iter()
        .filter(|row| row.on != Domain::Hermitian)
    {
        let Some(tensor) = row.cuda_tensor else {
            continue;
        };
        let expected = row.tensor.unwrap()(engine, &bad, split).err();
        assert_eq!(expected.is_none(), row.name == "inv", "{}", row.name);
        let actual = tensor(engine, cuda, &bad, split).err();
        assert_eq!(actual, expected, "{}", row.name);
        let Some(stack_form) = row.cuda_stack else {
            continue;
        };
        let actual = stack_form(engine, cuda, &stack, split).err();
        let expected = expected.map(BatchError::Operation);
        assert_eq!(actual, expected, "{}", row.name);
    }
}
