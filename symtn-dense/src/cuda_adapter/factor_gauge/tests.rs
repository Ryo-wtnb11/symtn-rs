//! The column gauge kernel against the Host gauge of the same raw factors,
//! bit for bit (NaN bit patterns folded: the GPU and the host CPU generate
//! different NaN payloads), in every payload dtype, over special values; and
//! its selection rule, as a reduction tree, against the Host's sequential
//! scan without a device.

use num_complex::{Complex32, Complex64};

use super::*;
use crate::factor_gauge::{first_largest, gauge_item, GaugeScalar, Item, Kind, Sweep};
use crate::tests::cuda_engine as engine;

/// The kernel's selection: each of `threads` threads scans its rows (`t`,
/// `t + threads`, ...) keeping the first strictly larger `norm_sqr`, then a
/// halving tree keeps the larger key, the lower row on a tie.
fn reduction_tree_pivot(column: &[Complex64], threads: usize) -> Option<usize> {
    let rows = column.len();
    let mut slots: Vec<(f64, usize)> = (0..threads)
        .map(|thread| {
            let mut best = (0.0, rows);
            for row in (thread..rows).step_by(threads) {
                let norm_sqr = column[row].norm_sqr();
                if best.0 < norm_sqr {
                    best = (norm_sqr, row);
                }
            }
            best
        })
        .collect();
    let mut half = threads / 2;
    while half > 0 {
        for thread in 0..half {
            let (a, b) = (slots[thread], slots[thread + half]);
            if b.0 > a.0 || (b.0 == a.0 && b.1 < a.1) {
                slots[thread] = b;
            }
        }
        half /= 2;
    }
    (slots[0].0 != 0.0).then_some(slots[0].1)
}

/// A deterministic stream over values that make the selection hard: exact
/// `norm_sqr` ties between different phases, signed zeros, NaN and
/// infinities.
struct Values(u64);

impl Values {
    fn next(&mut self) -> Complex64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        const PARTS: [(f64, f64); 12] = [
            (0.0, 0.0),
            (-0.0, -0.0),
            (3.0, 4.0),
            (-4.0, 3.0),
            (5.0, 0.0),
            (0.0, -5.0),
            (-1.0, 0.0),
            (0.5, -0.5),
            (f64::NAN, 0.0),
            (1.0, f64::NAN),
            (f64::INFINITY, 0.0),
            (-0.25, 0.0),
        ];
        let (re, im) = PARTS[(self.0 >> 33) as usize % PARTS.len()];
        Complex64::new(re, im)
    }
}

#[test]
fn the_reduction_tree_picks_the_hosts_first_largest_entry() {
    let mut values = Values(7);
    for rows in [1, 2, 3, 31, 256, 257, 700] {
        for _ in 0..64 {
            let column: Vec<Complex64> = (0..rows).map(|_| values.next()).collect();
            let host = first_largest(&column);
            for threads in [1, 2, 8, 256] {
                assert_eq!(
                    reduction_tree_pivot(&column, threads),
                    host,
                    "{threads} threads: {column:?}"
                );
            }
        }
    }
}

#[test]
fn only_compact_column_major_factors_are_launched() {
    assert!(compact_col_major(&[3, 2, 4], &[1, 3, 6]).is_ok());
    assert!(compact_col_major(&[1, 5], &[1, 1]).is_ok());
    for (shape, strides) in [
        (&[3, 2][..], &[2, 1][..]),
        (&[3, 2], &[1, 4]),
        (&[3, 2], &[1]),
        (&[3, 2], &[-1, 3]),
    ] {
        assert!(matches!(
            compact_col_major(shape, strides),
            Err(DenseError::ShapeMismatch { .. })
        ));
    }
}

trait Lane: CudaScalar + GaugeScalar + std::fmt::Debug {}
impl Lane for f32 {}
impl Lane for f64 {}
impl Lane for Complex32 {}
impl Lane for Complex64 {}

fn folded<D: Lane>(values: &[D]) -> Vec<[u64; 2]> {
    let fold = |x: f64| if x.is_nan() { 1 } else { x.to_bits() };
    values
        .iter()
        .map(|value| {
            let value = value.widen();
            [fold(value.re), fold(value.im)]
        })
        .collect()
}

/// The pivot columns the device must gauge exactly as the Host does, as
/// `(re, im)`; every other column of a factor comes from [`Values`].
fn special_columns() -> Vec<Vec<(f64, f64)>> {
    vec![
        // A tie whose first entry is negative.
        vec![(-0.5, 0.0), (0.5, 0.0), (0.3, 0.0)],
        // Equal `norm_sqr`, different phases: the first wins.
        vec![(0.0, 0.6), (-0.6, 0.0), (0.1, 0.1)],
        vec![(3.0, 4.0), (4.0, -3.0), (-5.0, 0.0)],
        // NaN off the pivot row, which the Host skips.
        vec![(f64::NAN, 0.0), (-2.0, 0.0), (1.0, 0.0)],
        vec![(1.0, f64::NAN), (0.0, -3.0), (0.5, 0.5)],
        // A zero column and signed zeros: no phase.
        vec![(-0.0, -0.0), (0.0, 0.0), (-0.0, 0.0)],
        vec![(-0.0, 0.0), (-3.0, 0.0), (0.0, -0.0)],
        // A pivot already real and positive: the bits stay.
        vec![(0.1, 0.2), (2.0, 0.0), (-1.0, 1.0)],
        // Subnormal and overflowing `norm_sqr`.
        vec![(-5e-324, 0.0), (0.0, 0.0), (0.0, 0.0)],
        vec![(-1e-160, 0.0), (1e-170, 1e-170), (0.0, 0.0)],
        vec![(-1e200, 0.0), (1.0, 0.0), (0.0, 0.0)],
        // An infinite pivot.
        vec![(-f64::INFINITY, 0.0), (1.0, 0.0), (0.0, 0.0)],
    ]
}

/// A `rows x columns` column-major factor: the special columns first (each
/// cut or padded to `rows` by small values that never beat its pivot), then
/// [`Values`]; one long column ties its first and last rows.
fn factor<D: Lane>(rows: usize, columns: usize, values: &mut Values) -> Vec<D> {
    let specials = special_columns();
    let make = |(re, im): (f64, f64)| D::narrow(Complex64::new(re, im));
    let mut data = Vec::with_capacity(rows * columns);
    for column in 0..columns {
        if let Some(special) = specials.get(column) {
            data.extend((0..rows).map(|row| match special.get(row) {
                Some(&value) => make(value),
                None => make((0.01 * (row % 5) as f64, -0.001 * (row % 3) as f64)),
            }));
        } else if column == specials.len() && rows > 256 {
            data.extend((0..rows).map(|row| match row {
                5 => make((0.0, -0.7)),
                _ if row == rows - 1 => make((0.7, 0.0)),
                _ => make((0.01, 0.01 * (row % 3) as f64)),
            }));
        } else {
            data.extend((0..rows).map(|_| D::narrow(values.next())));
        }
    }
    data
}

fn upload<D: Lane>(ctx: &CudaDenseContext, shape: Vec<usize>, data: Vec<D>) -> CudaDenseStorage {
    let host = Tensor::from_vec_col_major(shape, data).unwrap();
    let tensor = upload_tensor(&ctx.runtime, &host).unwrap();
    CudaDenseStorage::from_tensor::<D>("test_upload", tensor, ctx).unwrap()
}

/// The factor shape of `members` stacked `rows x columns` members: rank two
/// for a single member, as eager passes it.
fn shape(rows: usize, columns: usize, members: usize) -> Vec<usize> {
    match members {
        1 => vec![rows, columns],
        _ => vec![rows, columns, members],
    }
}

/// One launch on `members` stacked `rows x k` left factors (and `k x cols`
/// right factors when `cols` is given), against the Host gauge of each
/// member: [`Kind::SvdLeft`] with a right factor, [`Kind::Eigh`] without.
/// The launch costs one `gauge_ops` and moves nothing across the host
/// boundary.
fn matches_the_host<D: Lane>(
    ctx: &mut CudaDenseContext,
    rows: usize,
    k: usize,
    cols: Option<usize>,
    members: usize,
) {
    let mut values = Values((rows * 31 + k * 7 + members) as u64);
    let mut left: Vec<D> = (0..members)
        .flat_map(|_| factor::<D>(rows, k, &mut values))
        .collect();
    let mut right: Option<Vec<D>> = cols.map(|cols| {
        (0..k * cols * members)
            .map(|_| D::narrow(values.next()))
            .collect()
    });
    let mut device_left = upload(ctx, shape(rows, k, members), left.clone());
    let mut device_right = cols
        .zip(right.clone())
        .map(|(cols, data)| upload(ctx, shape(k, cols, members), data));

    let before = cuda_transfer_stats();
    cuda_column_gauge::<D>(ctx, &mut device_left, device_right.as_mut()).unwrap();
    let after = cuda_transfer_stats();
    assert_eq!(after.gauge_ops - before.gauge_ops, 1);
    assert_eq!(
        (
            after.h2d_calls - before.h2d_calls,
            after.d2h_calls - before.d2h_calls,
            after.device_allocs - before.device_allocs,
        ),
        (0, 0, 0)
    );

    let cols = cols.unwrap_or(0);
    for member in 0..members {
        let c = &mut left[member * rows * k..][..rows * k];
        let (kind, r, item) = match right.as_mut() {
            Some(right) => (
                Kind::SvdLeft,
                &mut right[member * k * cols..][..k * cols],
                Item {
                    c_rows: rows,
                    c_cols: k,
                    r_rows: k,
                    r_cols: cols,
                },
            ),
            None => (
                Kind::Eigh,
                &mut [][..],
                Item {
                    c_rows: rows,
                    c_cols: k,
                    r_rows: 0,
                    r_cols: 0,
                },
            ),
        };
        let mut multipliers = vec![D::NO_PHASE; item.r_rows];
        gauge_item(kind, item, c, r, &mut multipliers, &mut Sweep::Serial, 1);
    }
    let what = format!("{:?} {rows}x{k} cols {cols} members {members}", D::DTYPE);
    assert_eq!(
        folded(&device_left.download::<D>(ctx).unwrap()),
        folded(&left),
        "left: {what}"
    );
    if let (Some(device), Some(host)) = (device_right, right) {
        assert_eq!(
            folded(&device.download::<D>(ctx).unwrap()),
            folded(&host),
            "right: {what}"
        );
    }
}

fn every_shape<D: Lane>(ctx: &mut CudaDenseContext) {
    let columns = special_columns().len() + 3;
    // Compact SVD: square, tall, wide, a column longer than a CTA, and the
    // member hook.
    matches_the_host::<D>(ctx, 3, columns, Some(columns), 1);
    matches_the_host::<D>(ctx, columns + 4, columns, Some(columns), 1);
    matches_the_host::<D>(ctx, columns, columns, Some(columns + 9), 1);
    matches_the_host::<D>(ctx, 700, columns, Some(300), 1);
    matches_the_host::<D>(ctx, 4, columns, Some(5), 3);
    // Eigenvectors, single and stacked `[n, n, members]`.
    matches_the_host::<D>(ctx, columns, columns, None, 1);
    matches_the_host::<D>(ctx, columns, columns, None, 4);
    matches_the_host::<D>(ctx, 1, 1, None, 1);
}

fn context(engine: &mut tenferro_gpu::cuda::CudaEngine) -> CudaDenseContext<'_> {
    CudaDenseContext::new(engine).unwrap()
}

#[test]
#[ignore = "requires a real CUDA device"]
fn every_payload_matches_the_host_gauge_bit_for_bit() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    every_shape::<f32>(&mut ctx);
    every_shape::<f64>(&mut ctx);
    every_shape::<Complex32>(&mut ctx);
    every_shape::<Complex64>(&mut ctx);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn tied_pivots_take_the_first_row_by_hand() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    // Column 0 ties -0.5 and 0.5 (the first wins: phase -1); column 1
    // skips the NaN for -2 (phase -1); column 2 is positive already.
    let real = vec![-0.5, 0.5, 0.3, f64::NAN, -2.0, 1.0, 0.1, 2.0, -1.0];
    let mut left = upload(&ctx, vec![3, 3], real);
    let mut right = upload(&ctx, vec![3, 1], vec![1.0, 2.0, 3.0]);
    cuda_column_gauge::<f64>(&mut ctx, &mut left, Some(&mut right)).unwrap();
    let left = left.download::<f64>(&ctx).unwrap();
    assert_eq!(left[..3], [0.5, -0.5, -0.3]);
    assert!(left[3].is_nan());
    assert_eq!(left[4..], [2.0, -1.0, 0.1, 2.0, -1.0]);
    assert_eq!(right.download::<f64>(&ctx).unwrap(), [-1.0, -2.0, 3.0]);

    // |0.6i| == |-0.6|: row 0 wins, so the phase is i, not -1.
    let c = Complex64::new;
    let complex = vec![c(0.0, 0.6), c(-0.6, 0.0), c(0.1, 0.1)];
    let mut left = upload(&ctx, vec![3, 1], complex);
    let mut right = upload(&ctx, vec![1, 2], vec![c(1.0, 0.0), c(0.0, 1.0)]);
    cuda_column_gauge::<Complex64>(&mut ctx, &mut left, Some(&mut right)).unwrap();
    assert_eq!(
        left.download::<Complex64>(&ctx).unwrap(),
        [c(0.6, 0.0), c(0.0, 0.6), c(0.1, -0.1)]
    );
    assert_eq!(
        right.download::<Complex64>(&ctx).unwrap(),
        [c(0.0, 1.0), c(-1.0, 0.0)]
    );

    // The right factor has one row, so the second column has no partner.
    let mut left = upload(&ctx, vec![2, 2], vec![0.0, -1.0, -1.0, 0.0]);
    let mut right = upload(&ctx, vec![1, 1], vec![2.0]);
    cuda_column_gauge::<f64>(&mut ctx, &mut left, Some(&mut right)).unwrap();
    assert_eq!(left.download::<f64>(&ctx).unwrap(), [0.0, 1.0, -1.0, 0.0]);
    assert_eq!(right.download::<f64>(&ctx).unwrap(), [-2.0]);
}

#[test]
#[ignore = "requires a real CUDA device"]
fn a_right_factor_of_other_members_is_refused_before_the_launch() {
    let mut engine = engine();
    let mut ctx = context(&mut engine);
    let mut left = upload(&ctx, vec![3, 2], vec![1.0; 6]);
    let mut right = upload(&ctx, vec![2, 3, 2], vec![1.0; 12]);
    let before = cuda_transfer_stats().gauge_ops;
    assert!(matches!(
        cuda_column_gauge::<f64>(&mut ctx, &mut left, Some(&mut right)),
        Err(DenseError::ShapeMismatch { .. })
    ));
    assert_eq!(cuda_transfer_stats().gauge_ops, before);
}
