//! [`FactorGauge`]: the gauged factors equal MatrixAlgebraKit's `gaugefix!`
//! formulas applied serially to the same factors as solved, bit for bit, at
//! every sweep width and on every route; the structural zeros of a
//! triangular factor are left as solved.

use std::num::NonZeroUsize;

use super::*;
use crate::factor_gauge::{gauge_item, Item, Kind, Sweep};
use crate::{FactorDest, FactorGauge, FactorPlacement};
use tcontract_exec::{BatchPolicy, BatchStrategy, WorkModel};

/// A scalar of these tests and its exact widening.
trait GaugeTestScalar: crate::factor_gauge::GaugeScalar + std::fmt::Debug + 'static {
    fn make(value: Complex64) -> Self;
    fn wide(self) -> Complex64;
    fn bits(self) -> (u64, u64);
    /// The real scalar of a spectrum.
    type Real: Copy + Default + Into<f64> + 'static;
    fn spectrum_write(view: DenseViewMut<'_, Self::Real>) -> DenseWrite<'_>;
}

impl GaugeTestScalar for f32 {
    fn make(value: Complex64) -> Self {
        value.re as f32
    }
    fn wide(self) -> Complex64 {
        Complex64::new(self as f64, 0.0)
    }
    fn bits(self) -> (u64, u64) {
        (self.to_bits().into(), 0)
    }
    type Real = f32;
    fn spectrum_write(view: DenseViewMut<'_, f32>) -> DenseWrite<'_> {
        DenseWrite::F32(view)
    }
}

impl GaugeTestScalar for f64 {
    fn make(value: Complex64) -> Self {
        value.re
    }
    fn wide(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }
    fn bits(self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
    type Real = f64;
    fn spectrum_write(view: DenseViewMut<'_, f64>) -> DenseWrite<'_> {
        DenseWrite::F64(view)
    }
}

impl GaugeTestScalar for Complex64 {
    fn make(value: Complex64) -> Self {
        value
    }
    fn wide(self) -> Complex64 {
        self
    }
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
    type Real = f64;
    fn spectrum_write(view: DenseViewMut<'_, f64>) -> DenseWrite<'_> {
        DenseWrite::F64(view)
    }
}

impl GaugeTestScalar for Complex32 {
    fn make(value: Complex64) -> Self {
        Complex32::new(value.re as f32, value.im as f32)
    }
    fn wide(self) -> Complex64 {
        Complex64::new(self.re as f64, self.im as f64)
    }
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits().into(), self.im.to_bits().into())
    }
    type Real = f32;
    fn spectrum_write(view: DenseViewMut<'_, f32>) -> DenseWrite<'_> {
        DenseWrite::F32(view)
    }
}

/// MatrixAlgebraKit `sign_safe(z)`: `z / |z|`, one for zero.
fn sign_safe<T: GaugeTestScalar>(z: T) -> Option<T> {
    let z = z.wide();
    let norm = z.norm();
    (norm != 0.0).then(|| T::make(z / norm))
}

/// MatrixAlgebraKit `sign(_argmaxabs(v))` of the first largest-magnitude
/// entry, `None` when it is already real non-negative or zero.
fn sign_of_largest<T: GaugeTestScalar>(values: impl Iterator<Item = T>) -> Option<T> {
    let (mut best, mut best_norm) = (Complex64::new(0.0, 0.0), 0.0);
    for value in values {
        let value = value.wide();
        if best_norm < value.norm_sqr() {
            (best, best_norm) = (value, value.norm_sqr());
        }
    }
    (best_norm != 0.0 && !(best.im == 0.0 && best.re >= 0.0))
        .then(|| T::make(best / best_norm.sqrt()))
}

fn scale_col<T: GaugeTestScalar>(data: &mut [T], rows: usize, col: usize, s: T) {
    for value in &mut data[rows * col..][..rows] {
        *value = *value * s;
    }
}

fn scale_row<T: GaugeTestScalar>(data: &mut [T], rows: usize, row: usize, s: T) {
    for value in data.iter_mut().skip(row).step_by(rows) {
        *value = *value * s;
    }
}

/// MatrixAlgebraKit's `gaugefix!` of `kind` on column-major `c`
/// (`c_rows x c_cols`) and `r` (`r_rows x r_cols`), whole rows and columns.
fn reference<T: GaugeTestScalar>(kind: Kind, item: Item, c: &mut [T], r: &mut [T]) {
    let Item {
        c_rows,
        c_cols,
        r_rows,
        r_cols,
    } = item;
    let conj = |s: T| s.conj();
    match kind {
        Kind::Qr => {
            for j in 0..r_rows.min(r_cols) {
                if let Some(s) = sign_safe(r[j + r_rows * j]) {
                    scale_col(c, c_rows, j, s);
                    scale_row(r, r_rows, j, conj(s));
                }
            }
        }
        Kind::Lq => {
            for j in 0..c_rows.min(c_cols) {
                if let Some(s) = sign_safe(c[j + c_rows * j]) {
                    scale_col(c, c_rows, j, conj(s));
                    scale_row(r, r_rows, j, s);
                }
            }
        }
        // Eigh: `c` is `V`, `r` empty (`r_rows == 0`): MatrixAlgebraKit
        // `gaugefix!(eigh_full!, V)`, `V[:, j] .*= conj(sign(_argmaxabs(V[:, j])))`.
        Kind::SvdLeft | Kind::SvdFull | Kind::Eigh => {
            for j in 0..c_cols.max(r_rows) {
                if j < c_cols {
                    let column = c[c_rows * j..][..c_rows].iter().copied();
                    if let Some(s) = sign_of_largest(column) {
                        scale_col(c, c_rows, j, conj(s));
                        if j < r_rows {
                            scale_row(r, r_rows, j, s);
                        }
                    }
                } else {
                    let row = r.iter().copied().skip(j).step_by(r_rows);
                    if let Some(s) = sign_of_largest(row) {
                        scale_row(r, r_rows, j, conj(s));
                    }
                }
            }
        }
        Kind::SvdRight => {
            for j in 0..r_rows {
                let row = r.iter().copied().skip(j).step_by(r_rows);
                if let Some(s) = sign_of_largest(row) {
                    scale_row(r, r_rows, j, conj(s));
                    scale_col(c, c_rows, j, s);
                }
            }
        }
    }
}

/// Whether entry `(row, col)` of the row-scaled (`side == 1`) or
/// column-scaled (`side == 0`) factor is a structural zero of `kind`.
fn structural(kind: Kind, side: usize, row: usize, col: usize) -> bool {
    match (kind, side) {
        (Kind::Qr, 1) => row > col,
        (Kind::Lq, 0) => row < col,
        _ => false,
    }
}

/// Asserts `gauged` equals the reference gauge of `solved` bit for bit,
/// except that structural zeros keep their solved bits.
fn assert_gauged<T: GaugeTestScalar>(
    kind: Kind,
    item: Item,
    solved: [&[T]; 2],
    gauged: [&[T]; 2],
    what: &str,
) {
    let mut expected = [solved[0].to_vec(), solved[1].to_vec()];
    let [c, r] = &mut expected;
    reference(kind, item, c, r);
    let rows = [item.c_rows, item.r_rows];
    for side in 0..2 {
        for (index, (&got, &want)) in gauged[side].iter().zip(&expected[side]).enumerate() {
            let (row, col) = (index % rows[side], index / rows[side]);
            let want = if structural(kind, side, row, col) {
                solved[side][index]
            } else {
                want
            };
            assert_eq!(
                got.bits(),
                want.bits(),
                "{what}: factor {side} ({row}, {col}): {got:?} != {want:?}"
            );
        }
    }
}

fn entry(i: usize, salt: f64) -> Complex64 {
    let x = i as f64;
    Complex64::new((0.37 * x + salt).sin(), (0.91 * x - 2.0 * salt).cos())
}

/// A triangular factor's shape (zeros below `R`'s diagonal, above `L`'s),
/// one zero diagonal entry, one zero `U` column and one zero `Vh` row, so
/// every branch of the phase rules is reached.
fn fixture<T: GaugeTestScalar>(kind: Kind, item: Item) -> [Vec<T>; 2] {
    let mut factors = [
        (0..item.c_rows * item.c_cols)
            .map(|i| T::make(entry(i, 0.3)))
            .collect::<Vec<_>>(),
        (0..item.r_rows * item.r_cols)
            .map(|i| T::make(entry(i, 1.1)))
            .collect::<Vec<_>>(),
    ];
    let rows = [item.c_rows, item.r_rows];
    for (side, factor) in factors.iter_mut().enumerate() {
        for (index, value) in factor.iter_mut().enumerate() {
            if structural(kind, side, index % rows[side], index / rows[side]) {
                *value = T::make(Complex64::new(0.0, 0.0));
            }
        }
    }
    let zero = T::make(Complex64::new(0.0, 0.0));
    let [c, r] = &mut factors;
    match kind {
        Kind::Qr => r[3 + item.r_rows * 3] = zero,
        Kind::Lq => c[3 + item.c_rows * 3] = zero,
        Kind::Eigh => c[item.c_rows * 2..][..item.c_rows].fill(zero),
        _ => {
            c[item.c_rows * 2..][..item.c_rows].fill(zero);
            r.iter_mut()
                .skip(5)
                .step_by(item.r_rows)
                .for_each(|v| *v = zero);
        }
    }
    factors
}

/// Every gauge on tall, wide and square factors (`(c_rows, c_cols)`,
/// `(r_rows, r_cols)`), each larger than one 64-row phase tile.
fn cases() -> Vec<(Kind, Item)> {
    let item = |c: [usize; 2], r: [usize; 2]| Item {
        c_rows: c[0],
        c_cols: c[1],
        r_rows: r[0],
        r_cols: r[1],
    };
    let mut cases = Vec::new();
    for (m, n) in [(90, 70), (70, 90), (80, 80)] {
        let k = usize::min(m, n);
        for kind in [Kind::Qr, Kind::Lq, Kind::SvdLeft, Kind::SvdRight] {
            cases.push((kind, item([m, k], [k, n])));
        }
        cases.push((Kind::Qr, item([m, m], [m, n])));
        cases.push((Kind::SvdFull, item([m, m], [n, n])));
    }
    for n in [70, 90] {
        cases.push((Kind::Eigh, item([n, n], [0, 0])));
    }
    cases
}

fn sweeps_at_every_width_match_the_reference<T: GaugeTestScalar>() {
    let mut engine = CpuEngine::new(Pool::builder().threads(8).build().unwrap());
    engine
        .with_linalg_pool(|exec, _| {
            for (kind, item) in cases() {
                let solved = fixture::<T>(kind, item);
                for width in [1, 2, 3, 4, 8] {
                    let [mut c, mut r] = solved.clone();
                    let mut multipliers = vec![T::NO_PHASE; item.r_rows];
                    let mut token = exec.reborrow().limit(NonZeroUsize::new(width).unwrap());
                    gauge_item(
                        kind,
                        item,
                        &mut c,
                        &mut r,
                        &mut multipliers,
                        &mut Sweep::Team(&mut token),
                        width,
                    );
                    let what = format!(
                        "{kind:?} {}x{} / {}x{} at width {width}",
                        item.c_rows, item.c_cols, item.r_rows, item.r_cols
                    );
                    assert_gauged(kind, item, [&solved[0], &solved[1]], [&c, &r], &what);
                }
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn sweeps_at_every_width_match_the_reference_f64() {
    sweeps_at_every_width_match_the_reference::<f64>();
}

#[test]
fn sweeps_at_every_width_match_the_reference_c64() {
    sweeps_at_every_width_match_the_reference::<Complex64>();
}

#[test]
fn sweeps_at_every_width_match_the_reference_f32() {
    sweeps_at_every_width_match_the_reference::<f32>();
}

#[test]
fn sweeps_at_every_width_match_the_reference_c32() {
    sweeps_at_every_width_match_the_reference::<Complex32>();
}

/// The owned compatibility route: [`DenseExecutor`]'s defaults over the
/// native per-matrix entries.
struct OwnedOnly;

impl DenseExecutor for OwnedOnly {
    fn svd(
        &mut self,
        engine: &mut dyn Engine,
        input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        DefaultDenseExecutor::new().svd(engine, input)
    }

    fn qr(
        &mut self,
        engine: &mut dyn Engine,
        input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        DefaultDenseExecutor::new().qr(engine, input)
    }

    fn eigh(
        &mut self,
        engine: &mut dyn Engine,
        input: DenseRead<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        DefaultDenseExecutor::new().eigh(engine, input)
    }

    fn qr_into(
        &mut self,
        engine: &mut dyn Engine,
        input: DenseRead<'_>,
        q: DenseWrite<'_>,
        r: DenseWrite<'_>,
    ) -> Result<(), DenseError> {
        DefaultDenseExecutor::new().qr_into(engine, input, q, r)
    }

    fn dot_general_into(
        &mut self,
        engine: &mut dyn Engine,
        out: DenseWrite<'_>,
        lhs: DenseRead<'_>,
        rhs: DenseRead<'_>,
        config: &DenseDotConfig,
    ) -> Result<(), DenseError> {
        DefaultDenseExecutor::new().dot_general_into(engine, out, lhs, rhs, config)
    }
}

/// The placed `[first, last]` factor shapes of `op` on an `m x n` input.
fn factor_shapes(
    op: DenseFactorization,
    placement: FactorPlacement,
    [m, n]: [usize; 2],
) -> [[usize; 2]; 2] {
    let k = m.min(n);
    let adjoint = placement == FactorPlacement::Adjoint;
    match op {
        DenseFactorization::Qr if adjoint => [[n, k], [k, m]],
        DenseFactorization::Qr | DenseFactorization::Lq => [[m, k], [k, n]],
        DenseFactorization::QrFull => [[m, m], [m, n]],
        DenseFactorization::Svd if adjoint => [[n, k], [k, m]],
        DenseFactorization::Svd => [[m, k], [k, n]],
        DenseFactorization::SvdFull if adjoint => [[n, n], [m, m]],
        DenseFactorization::SvdFull => [[m, m], [n, n]],
        _ => unreachable!(),
    }
}

/// One input: column-major `m x n` items, `batch` of them (rank three when
/// `batch > 1`).
type Input<T> = (Vec<T>, [usize; 2], usize);

/// `head` followed by the batch extent, when there is one.
fn batched(head: &[usize], batch: usize) -> Vec<usize> {
    let mut shape = head.to_vec();
    if batch > 1 {
        shape.push(batch);
    }
    shape
}

/// Column-major strides of `shape`.
fn col_major(shape: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .scan(1, |step, &dim| {
            let stride = *step;
            *step *= dim;
            Some(stride)
        })
        .collect()
}

/// One batch of `inputs` into fresh destinations brought to `gauge`: each
/// input's `[first, last]` factors, items consecutive.
fn solve<T: GaugeTestScalar>(
    dense: &mut dyn DenseExecutor,
    engine: &mut dyn Engine,
    op: DenseFactorization,
    placement: FactorPlacement,
    gauge: FactorGauge,
    inputs: &[Input<T>],
) -> Vec<[Vec<T>; 2]> {
    let svd = matches!(op, DenseFactorization::Svd | DenseFactorization::SvdFull);
    let zero = T::make(Complex64::new(0.0, 0.0));
    // Per input: input, first, last and spectrum shapes.
    let shapes = inputs
        .iter()
        .map(|(_, dims, batch)| {
            let [a, b] = factor_shapes(op, placement, *dims);
            [
                batched(dims, *batch),
                batched(&a, *batch),
                batched(&b, *batch),
                batched(&[dims[0].min(dims[1])], *batch),
            ]
        })
        .collect::<Vec<_>>();
    let strides = shapes
        .iter()
        .map(|shapes| shapes.clone().map(|shape| col_major(&shape)))
        .collect::<Vec<_>>();
    let len = |shape: &Vec<usize>| shape.iter().product::<usize>();
    let mut factors = shapes
        .iter()
        .map(|s| [vec![zero; len(&s[1])], vec![zero; len(&s[2])]])
        .collect::<Vec<_>>();
    let mut spectra = shapes
        .iter()
        .map(|s| vec![T::Real::default(); len(&s[3])])
        .collect::<Vec<_>>();
    let reads = inputs
        .iter()
        .zip(shapes.iter().zip(&strides))
        .map(|((data, _, _), (shape, strides))| {
            T::read(DenseView::new(data, &shape[0], &strides[0], 0).unwrap())
        })
        .collect::<Vec<_>>();
    {
        let mut dests = factors
            .iter_mut()
            .zip(&mut spectra)
            .zip(shapes.iter().zip(&strides))
            .map(|(([first, last], spectrum), (shape, strides))| {
                let write = |data, shape, strides| {
                    T::write(DenseViewMut::new(data, shape, strides, 0).unwrap())
                };
                let first = write(first, &shape[1], &strides[1]);
                let last = write(last, &shape[2], &strides[2]);
                let outputs = if svd {
                    let s = DenseViewMut::new(spectrum, &shape[3], &strides[3], 0).unwrap();
                    [Some(first), Some(T::spectrum_write(s)), Some(last)]
                } else {
                    [Some(first), Some(last), None]
                };
                FactorDest::new(outputs, placement).with_gauge(gauge)
            })
            .collect::<Vec<_>>();
        dense
            .factorize_batch_into(engine, op, &reads, &mut dests, &mut |_, _, outcome| {
                outcome.map_err(FactorFailure::into_error)
            })
            .unwrap();
    }
    factors
}

/// A tall, a wide and a square block with a zero column, whose QR has a
/// zero diagonal entry, and a rank-three block of three wide items, which
/// reuse one lane's multipliers.
fn blocks<T: GaugeTestScalar>() -> Vec<Input<T>> {
    [([90, 40], 1), ([40, 90], 1), ([64, 64], 1), ([30, 50], 3)]
        .into_iter()
        .enumerate()
        .map(|(b, ([m, n], batch))| {
            let mut data = (0..m * n * batch)
                .map(|i| T::make(entry(i, b as f64 + 0.5)))
                .collect::<Vec<_>>();
            if m == n {
                data[..m].fill(T::make(Complex64::new(0.0, 0.0)));
            }
            (data, [m, n], batch)
        })
        .collect()
}

fn lanes_and_owned_route_match_the_reference<T: GaugeTestScalar>() {
    use DenseFactorization as Op;
    let pd = FactorGauge::PositiveDiagonal;
    let (left, right) = (FactorGauge::LargestInLeft, FactorGauge::LargestInRight);
    let (direct, adjoint) = (FactorPlacement::AsComputed, FactorPlacement::Adjoint);
    let ops = [
        (Op::Qr, direct, pd),
        (Op::Qr, adjoint, pd),
        (Op::Lq, direct, pd),
        (Op::QrFull, direct, pd),
        (Op::Svd, direct, left),
        (Op::Svd, adjoint, left),
        (Op::Svd, direct, right),
        (Op::SvdFull, direct, left),
        (Op::SvdFull, adjoint, left),
    ];
    // Every block on the whole engine, under a work model that prices any
    // sweep above a dispatch, so each gauge splits over the full width.
    let mut model = WorkModel::default();
    model.muladds_per_ns = 1e-6;
    let slow = BatchPolicy::new(BatchStrategy::Inner).with_model(model);
    let mut routes: Vec<(String, Box<dyn DenseExecutor>, CpuEngine)> = Vec::new();
    for threads in [1, 2, 4, 8] {
        let engine = || CpuEngine::new(Pool::builder().threads(threads).build().unwrap());
        routes.push((
            format!("lanes p={threads}"),
            Box::new(DefaultDenseExecutor::new()),
            engine(),
        ));
        routes.push((
            format!("lanes p={threads} split"),
            Box::new(DefaultDenseExecutor::new()),
            engine().with_batch_policy(slow),
        ));
    }
    routes.push(("owned".into(), Box::new(OwnedOnly), CpuEngine::serial()));
    let all = blocks::<T>();
    for (route, dense, engine) in &mut routes {
        for (op, placement, gauge) in ops {
            // The owned route has no batched full SVD.
            let owned_full = route == "owned" && op == Op::SvdFull;
            let inputs = if owned_full { &all[..3] } else { &all[..] };
            let solved = solve(
                &mut **dense,
                engine,
                op,
                placement,
                FactorGauge::AsSolved,
                inputs,
            );
            let gauged = solve(&mut **dense, engine, op, placement, gauge, inputs);
            let kind = crate::factor_gauge::kind(op, placement, gauge).unwrap();
            for (((solved, gauged), (_, dims, batch)), block) in
                solved.iter().zip(&gauged).zip(inputs).zip(0..)
            {
                let [a, b] = factor_shapes(op, placement, *dims);
                let item = Item {
                    c_rows: a[0],
                    c_cols: a[1],
                    r_rows: b[0],
                    r_cols: b[1],
                };
                let (c_len, r_len) = (a[0] * a[1], b[0] * b[1]);
                for index in 0..*batch {
                    let what = format!(
                        "{route} {op:?} {placement:?} {gauge:?} block {block} item {index}"
                    );
                    let (c, r) = (
                        index * c_len..(index + 1) * c_len,
                        index * r_len..(index + 1) * r_len,
                    );
                    assert_gauged(
                        kind,
                        item,
                        [&solved[0][c.clone()], &solved[1][r.clone()]],
                        [&gauged[0][c], &gauged[1][r]],
                        &what,
                    );
                }
            }
        }
    }
}

#[test]
fn lanes_and_owned_route_match_the_reference_f64() {
    lanes_and_owned_route_match_the_reference::<f64>();
}

#[test]
fn lanes_and_owned_route_match_the_reference_c64() {
    lanes_and_owned_route_match_the_reference::<Complex64>();
}

#[test]
fn lanes_and_owned_route_match_the_reference_c32() {
    lanes_and_owned_route_match_the_reference::<Complex32>();
}

#[test]
fn a_gauge_the_op_does_not_have_is_refused() {
    let data = [1.0f64, 2.0, 3.0, 4.0];
    let input = [DenseRead::F64(
        DenseView::new(&data, &[2, 2], &[1, 2], 0).unwrap(),
    )];
    let (mut q, mut r) = ([0.0f64; 4], [0.0f64; 4]);
    let mut dests = [FactorDest::new(
        [
            Some(DenseWrite::F64(
                DenseViewMut::new(&mut q, &[2, 2], &[1, 2], 0).unwrap(),
            )),
            Some(DenseWrite::F64(
                DenseViewMut::new(&mut r, &[2, 2], &[1, 2], 0).unwrap(),
            )),
            None,
        ],
        FactorPlacement::AsComputed,
    )
    .with_gauge(FactorGauge::LargestInLeft)];
    let refused = DefaultDenseExecutor::new().factorize_batch_into(
        &mut CpuEngine::serial(),
        DenseFactorization::Qr,
        &input,
        &mut dests,
        &mut |_, _, _| Ok(()),
    );
    assert!(matches!(refused, Err(DenseError::Unsupported { .. })));
}

#[test]
fn positive_diagonal_qr_matches_tensorkit() {
    // TensorKit 0.17 / MatrixAlgebraKit 0.6.8 `qr_compact` of
    // A = [-1 2; 3 4; 5 -6] (positive by default), column-major.
    let q_ref = [
        -0.16903085094570325,
        0.50709255283711,
        0.8451542547285166,
        0.21398024625545642,
        0.8559209850218259,
        -0.4707565417620042,
    ];
    let r_ref = [
        5.916079783099615,
        0.0,
        -3.380617018914066,
        6.676183683170241,
    ];
    // The equally valid QR with both diagonal signs flipped.
    let mut q = q_ref.map(|v: f64| -v);
    let mut r = r_ref.map(|v: f64| -v);
    let item = Item {
        c_rows: 3,
        c_cols: 2,
        r_rows: 2,
        r_cols: 2,
    };
    let mut multipliers = [0.0f64; 2];
    gauge_item(
        Kind::Qr,
        item,
        &mut q,
        &mut r,
        &mut multipliers,
        &mut Sweep::Serial,
        1,
    );
    for (value, reference) in q.iter().chain(&r).zip(q_ref.iter().chain(&r_ref)) {
        assert!((value - reference).abs() < 1e-14, "{value} != {reference}");
    }
}

/// Hermitian blocks of one eigh batch: `1 x 1`, a `40 x 40`, a `24 x 24`
/// with a degenerate spectrum (`V_jk = e^{i(t_j - t_k)}`, of rank at most
/// two, so zero is an eigenvalue of multiplicity at least 22) and a rank-three
/// block of three `30 x 30` items.
fn hermitian_blocks<T: GaugeTestScalar>() -> Vec<Input<T>> {
    let general = |n: usize, batch: usize, salt: f64| {
        let mut data = Vec::with_capacity(n * n * batch);
        for item in 0..batch {
            for col in 0..n {
                for row in 0..n {
                    let e = |i: usize, j: usize| entry(item * n * n + i + n * j, salt);
                    data.push(T::make(e(row, col) + e(col, row).conj()));
                }
            }
        }
        (data, [n, n], batch)
    };
    let degenerate = |n: usize| {
        let t = |j: usize| 0.7 * j as f64;
        let data = (0..n * n)
            .map(|i| T::make(Complex64::from_polar(1.0, t(i % n) - t(i / n))))
            .collect();
        (data, [n, n], 1)
    };
    vec![
        general(1, 1, 0.2),
        general(40, 1, 0.9),
        degenerate(24),
        general(30, 3, 1.7),
    ]
}

/// One eigh batch of `inputs` into fresh destinations brought to `gauge`:
/// each input's values and vectors, items consecutive.
fn solve_eigh<T: GaugeTestScalar>(
    dense: &mut dyn DenseExecutor,
    engine: &mut dyn Engine,
    gauge: FactorGauge,
    inputs: &[Input<T>],
) -> Vec<(Vec<T::Real>, Vec<T>)> {
    let shapes = inputs
        .iter()
        .map(|(_, [n, _], batch)| {
            [
                batched(&[*n, *n], *batch),
                batched(&[*n], *batch),
                batched(&[*n, *n], *batch),
            ]
        })
        .collect::<Vec<_>>();
    let strides = shapes
        .iter()
        .map(|shapes| shapes.clone().map(|shape| col_major(&shape)))
        .collect::<Vec<_>>();
    let len = |shape: &Vec<usize>| shape.iter().product::<usize>();
    let mut outputs = shapes
        .iter()
        .map(|s| {
            let zero = T::make(Complex64::new(0.0, 0.0));
            (vec![T::Real::default(); len(&s[1])], vec![zero; len(&s[2])])
        })
        .collect::<Vec<_>>();
    let reads = inputs
        .iter()
        .zip(shapes.iter().zip(&strides))
        .map(|((data, _, _), (shape, strides))| {
            T::read(DenseView::new(data, &shape[0], &strides[0], 0).unwrap())
        })
        .collect::<Vec<_>>();
    {
        let mut dests = outputs
            .iter_mut()
            .zip(shapes.iter().zip(&strides))
            .map(|((values, vectors), (shape, strides))| {
                let values = DenseViewMut::new(values, &shape[1], &strides[1], 0).unwrap();
                let vectors = DenseViewMut::new(vectors, &shape[2], &strides[2], 0).unwrap();
                FactorDest::new(
                    [
                        Some(T::spectrum_write(values)),
                        Some(T::write(vectors)),
                        None,
                    ],
                    FactorPlacement::AsComputed,
                )
                .with_gauge(gauge)
            })
            .collect::<Vec<_>>();
        dense
            .factorize_batch_into(
                engine,
                DenseFactorization::Eigh,
                &reads,
                &mut dests,
                &mut |_, _, outcome| outcome.map_err(FactorFailure::into_error),
            )
            .unwrap();
    }
    outputs
}

/// Eigh brought to [`FactorGauge::LargestInLeft`] on the lanes (every
/// width, with and without splitting the gauge over the block's team) and on
/// the owned route: the eigenvalues are the solver's, bit for bit, and each
/// eigenvector column is MatrixAlgebraKit's `gaugefix!(eigh_full!)` of the
/// same solve's column, bit for bit.
fn eigh_lanes_and_owned_route_match_the_reference<T: GaugeTestScalar>() {
    let mut model = WorkModel::default();
    model.muladds_per_ns = 1e-6;
    let slow = BatchPolicy::new(BatchStrategy::Inner).with_model(model);
    let mut routes: Vec<(String, Box<dyn DenseExecutor>, CpuEngine)> = Vec::new();
    for threads in [1, 2, 4, 8] {
        let engine = || CpuEngine::new(Pool::builder().threads(threads).build().unwrap());
        routes.push((
            format!("lanes p={threads}"),
            Box::new(DefaultDenseExecutor::new()),
            engine(),
        ));
        routes.push((
            format!("lanes p={threads} split"),
            Box::new(DefaultDenseExecutor::new()),
            engine().with_batch_policy(slow),
        ));
    }
    routes.push(("owned".into(), Box::new(OwnedOnly), CpuEngine::serial()));
    let inputs = hermitian_blocks::<T>();
    for (route, dense, engine) in &mut routes {
        let solved = solve_eigh(&mut **dense, engine, FactorGauge::AsSolved, &inputs);
        let gauged = solve_eigh(&mut **dense, engine, FactorGauge::LargestInLeft, &inputs);
        for (block, ((solved, gauged), (_, [n, _], batch))) in
            solved.iter().zip(&gauged).zip(&inputs).enumerate()
        {
            let what = format!("{route} eigh block {block}");
            let bits = |values: &[T::Real]| {
                values
                    .iter()
                    .map(|&v| Into::<f64>::into(v).to_bits())
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&solved.0), bits(&gauged.0), "{what}: values");
            let item = Item {
                c_rows: *n,
                c_cols: *n,
                r_rows: 0,
                r_cols: 0,
            };
            for index in 0..*batch {
                let v = index * n * n..(index + 1) * n * n;
                assert_gauged(
                    Kind::Eigh,
                    item,
                    [&solved.1[v.clone()], &[]],
                    [&gauged.1[v], &[]],
                    &format!("{what} item {index}"),
                );
            }
        }
    }
}

#[test]
fn eigh_lanes_and_owned_route_match_the_reference_f64() {
    eigh_lanes_and_owned_route_match_the_reference::<f64>();
}

#[test]
fn eigh_lanes_and_owned_route_match_the_reference_c64() {
    eigh_lanes_and_owned_route_match_the_reference::<Complex64>();
}

#[test]
fn eigh_lanes_and_owned_route_match_the_reference_f32() {
    eigh_lanes_and_owned_route_match_the_reference::<f32>();
}

#[test]
fn eigh_lanes_and_owned_route_match_the_reference_c32() {
    eigh_lanes_and_owned_route_match_the_reference::<Complex32>();
}

/// [`crate::gauge_eigenvectors`], the entry for eigenvectors solved outside a
/// destination batch: every item of a rank-three compact input (one with a
/// zero column) as the reference; a strided view and a vector are refused as
/// malformed shapes.
fn gauge_eigenvectors_matches_the_reference<T: GaugeTestScalar>() {
    let (rows, cols, batch) = (5, 4, 3);
    let item = Item {
        c_rows: rows,
        c_cols: cols,
        r_rows: 0,
        r_cols: 0,
    };
    let mut solved = (0..rows * cols * batch)
        .map(|i| T::make(entry(i, 2.3)))
        .collect::<Vec<_>>();
    solved[rows * cols + rows..][..rows].fill(T::make(Complex64::new(0.0, 0.0)));
    let mut gauged = solved.clone();
    let shape = [rows, cols, batch];
    let strides = col_major(&shape);
    let mut write = T::write(DenseViewMut::new(&mut gauged, &shape, &strides, 0).unwrap());
    crate::gauge_eigenvectors(&mut write).unwrap();
    for index in 0..batch {
        let v = index * rows * cols..(index + 1) * rows * cols;
        let what = format!("item {index}");
        assert_gauged(
            Kind::Eigh,
            item,
            [&solved[v.clone()], &[]],
            [&gauged[v], &[]],
            &what,
        );
    }
    let mut data = solved.clone();
    let (shape, strides) = ([rows, cols], [2, 2 * rows]);
    let mut strided = T::write(DenseViewMut::new(&mut data, &shape, &strides, 0).unwrap());
    assert!(matches!(
        crate::gauge_eigenvectors(&mut strided),
        Err(DenseError::ShapeMismatch { .. })
    ));
    let (shape, strides) = ([rows], [1]);
    let mut vector = T::write(DenseViewMut::new(&mut data, &shape, &strides, 0).unwrap());
    assert!(matches!(
        crate::gauge_eigenvectors(&mut vector),
        Err(DenseError::ShapeMismatch { .. })
    ));
}

#[test]
fn gauge_eigenvectors_refuses_a_non_floating_dtype() {
    let mut data = [1i64, -2, 3, -4];
    let mut write = DenseWrite::I64(DenseViewMut::new(&mut data, &[2, 2], &[1, 2], 0).unwrap());
    assert!(matches!(
        crate::gauge_eigenvectors(&mut write),
        Err(DenseError::Unsupported { .. })
    ));
}

#[test]
fn gauge_eigenvectors_matches_the_reference_all_dtypes() {
    gauge_eigenvectors_matches_the_reference::<f32>();
    gauge_eigenvectors_matches_the_reference::<f64>();
    gauge_eigenvectors_matches_the_reference::<Complex32>();
    gauge_eigenvectors_matches_the_reference::<Complex64>();
}
