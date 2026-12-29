//! `DenseExecutor::factorize_batch_into`: whole-batch destination
//! validation before any solve; the native lanes' destination
//! writes against the native owned batch, placed, their full QR and null
//! basis laws on strided transposed reads and their full SVD laws; and the
//! destination-only
//! polar decompositions, Hermitian exponential and inverse against their
//! laws and closed forms.

use super::*;
use crate::{FactorDest, FactorFailure, FactorPlacement};

/// A scalar of the destination tests: its dtype-erased views and an exact
/// widening for bit comparisons.
trait Elem: Copy + std::fmt::Debug + 'static {
    type Real: Elem;
    /// The dtype of a general eigendecomposition's outputs.
    type Eig: Elem;
    fn make(value: Complex64) -> Self;
    fn to_c64(self) -> Complex64;
    fn read(view: DenseView<'_, Self>) -> DenseRead<'_>;
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_>;
    fn slice(tensor: &DenseTensor) -> &[Self];
}

macro_rules! elem {
    ($ty:ty, $real:ty, $eig:ty, $variant:ident, $slice:ident, |$v:ident| $make:expr, |$w:ident| $widen:expr) => {
        impl Elem for $ty {
            type Real = $real;
            type Eig = $eig;
            fn make($v: Complex64) -> Self {
                $make
            }
            fn to_c64(self) -> Complex64 {
                let $w = self;
                $widen
            }
            fn read(view: DenseView<'_, Self>) -> DenseRead<'_> {
                DenseRead::$variant(view)
            }
            fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_> {
                DenseWrite::$variant(view)
            }
            fn slice(tensor: &DenseTensor) -> &[Self] {
                tensor.$slice().unwrap()
            }
        }
    };
}

elem!(
    f32,
    f32,
    Complex32,
    F32,
    as_f32_slice,
    |v| v.re as f32,
    |w| Complex64::from(f64::from(w))
);
elem!(f64, f64, Complex64, F64, as_f64_slice, |v| v.re, |w| {
    Complex64::from(w)
});
elem!(
    Complex32,
    f32,
    Complex32,
    C32,
    as_c32_slice,
    |v| Complex32::new(v.re as f32, v.im as f32),
    |w| Complex64::new(w.re as f64, w.im as f64)
);
elem!(Complex64, f64, Complex64, C64, as_c64_slice, |v| v, |w| w);

/// Column-major strides of `shape`.
fn strides(shape: &[usize]) -> Vec<usize> {
    let mut step = 1;
    shape
        .iter()
        .map(|&dim| {
            let stride = step;
            step *= dim;
            stride
        })
        .collect()
}

/// One input's owned destination buffers and their layouts.
struct Buffers<T: Elem> {
    factors: [Vec<T>; 2],
    /// Where the first factor's view starts in its buffer.
    offset: usize,
    spectrum: Vec<T::Real>,
    shapes: [Vec<usize>; 3],
    strides: [Vec<usize>; 3],
}

/// The destination shapes of `op` on an input of `shape` under `placement`.
fn dest_shapes(
    op: DenseFactorization,
    shape: &[usize],
    placement: FactorPlacement,
) -> [Vec<usize>; 3] {
    let (m, n, batch) = (shape[0], shape[1], &shape[2..]);
    let k = m.min(n);
    let with = |head: &[usize]| [head, batch].concat();
    let adjoint = placement == FactorPlacement::Adjoint;
    match op {
        DenseFactorization::Qr if adjoint => [with(&[n, k]), with(&[k, m]), vec![]],
        DenseFactorization::Qr | DenseFactorization::Lq => [with(&[m, k]), with(&[k, n]), vec![]],
        DenseFactorization::Svd if adjoint => [with(&[n, k]), with(&[k]), with(&[k, m])],
        DenseFactorization::Svd => [with(&[m, k]), with(&[k]), with(&[k, n])],
        DenseFactorization::SvdFull if adjoint => [with(&[n, n]), with(&[k]), with(&[m, m])],
        DenseFactorization::SvdFull => [with(&[m, m]), with(&[k]), with(&[n, n])],
        DenseFactorization::Eigh | DenseFactorization::Eig => [with(&[m]), with(&[m, m]), vec![]],
        DenseFactorization::EighVals | DenseFactorization::EigVals => [with(&[m]), vec![], vec![]],
        DenseFactorization::SvdVals => [with(&[k]), vec![], vec![]],
        DenseFactorization::QrFull => [with(&[m, m]), with(&[m, n]), vec![]],
        DenseFactorization::QrNull => [with(&[m, m - k]), vec![], vec![]],
        DenseFactorization::LeftPolar => [with(&[m, n]), with(&[n, n]), vec![]],
        DenseFactorization::RightPolar => [with(&[m, m]), with(&[m, n]), vec![]],
        DenseFactorization::ExpViaEigh
        | DenseFactorization::ExpViaPade
        | DenseFactorization::Inv => [with(&[m, m]), vec![], vec![]],
        DenseFactorization::Solve => [with(&[m, n]), vec![], vec![]],
    }
}

impl<T: Elem> Buffers<T> {
    /// Sentinel-filled buffers of the shapes `shapes`, in the op's output
    /// order (the spectrum is output 1 for SVD, 0 for eigh and the real
    /// values-only ops; a general eigendecomposition has only outputs of `T`).
    fn new(op: DenseFactorization, shapes: [Vec<usize>; 3], sentinel: f64) -> Self {
        let len = |shape: &Vec<usize>| shape.iter().product::<usize>();
        let fill = Complex64::new(sentinel, 0.0);
        let (factor_shapes, spectrum_shape): ([&Vec<usize>; 2], &Vec<usize>) = match op {
            DenseFactorization::Svd | DenseFactorization::SvdFull => {
                ([&shapes[0], &shapes[2]], &shapes[1])
            }
            DenseFactorization::Eigh
            | DenseFactorization::EighVals
            | DenseFactorization::SvdVals => ([&shapes[1], &shapes[2]], &shapes[0]),
            _ => ([&shapes[0], &shapes[1]], &shapes[2]),
        };
        Self {
            factors: factor_shapes.map(|shape| vec![T::make(fill); len(shape)]),
            offset: 0,
            spectrum: vec![
                T::Real::make(fill);
                if spectrum_shape.is_empty() {
                    0
                } else {
                    len(spectrum_shape)
                }
            ],
            strides: [
                strides(&shapes[0]),
                strides(&shapes[1]),
                strides(&shapes[2]),
            ],
            shapes,
        }
    }

    fn dest(&mut self, op: DenseFactorization, placement: FactorPlacement) -> FactorDest<'_> {
        let [a, b] = &mut self.factors;
        let view = |data, index: usize, offset| -> DenseViewMut<'_, _> {
            DenseViewMut::new(data, &self.shapes[index], &self.strides[index], offset).unwrap()
        };
        let outputs = match op {
            DenseFactorization::Svd | DenseFactorization::SvdFull => [
                Some(T::write(view(a, 0, self.offset))),
                Some(T::Real::write(
                    DenseViewMut::new(&mut self.spectrum, &self.shapes[1], &self.strides[1], 0)
                        .unwrap(),
                )),
                Some(T::write(view(b, 2, 0))),
            ],
            DenseFactorization::Eigh
            | DenseFactorization::EighVals
            | DenseFactorization::SvdVals => [
                Some(T::Real::write(
                    DenseViewMut::new(&mut self.spectrum, &self.shapes[0], &self.strides[0], 0)
                        .unwrap(),
                )),
                (op == DenseFactorization::Eigh).then(|| T::write(view(a, 1, self.offset))),
                None,
            ],
            DenseFactorization::EigVals
            | DenseFactorization::QrNull
            | DenseFactorization::ExpViaEigh
            | DenseFactorization::ExpViaPade
            | DenseFactorization::Inv
            | DenseFactorization::Solve => [Some(T::write(view(a, 0, self.offset))), None, None],
            _ => [
                Some(T::write(view(a, 0, self.offset))),
                Some(T::write(view(b, 1, 0))),
                None,
            ],
        };
        FactorDest::new(outputs, placement)
    }

    /// Every element, widened, in output order.
    fn widened(&self, op: DenseFactorization) -> Vec<Vec<Complex64>> {
        let factor = |data: &[T]| data.iter().map(|&value| value.to_c64()).collect();
        let spectrum = self.spectrum.iter().map(|&value| value.to_c64()).collect();
        match op {
            DenseFactorization::Svd | DenseFactorization::SvdFull => {
                vec![
                    factor(&self.factors[0][self.offset..]),
                    spectrum,
                    factor(&self.factors[1]),
                ]
            }
            DenseFactorization::Eigh => vec![spectrum, factor(&self.factors[0][self.offset..])],
            DenseFactorization::EighVals | DenseFactorization::SvdVals => vec![spectrum],
            DenseFactorization::EigVals
            | DenseFactorization::QrNull
            | DenseFactorization::ExpViaEigh
            | DenseFactorization::ExpViaPade
            | DenseFactorization::Inv
            | DenseFactorization::Solve => {
                vec![factor(&self.factors[0][self.offset..])]
            }
            _ => vec![
                factor(&self.factors[0][self.offset..]),
                factor(&self.factors[1]),
            ],
        }
    }
}

/// The conjugate transpose of each `rows x cols` item of `data`, written
/// out entry by entry as the oracle of the adjoint placement.
fn adjoint_items(data: &[Complex64], rows: usize, cols: usize) -> Vec<Complex64> {
    let mut out = vec![Complex64::default(); data.len()];
    for item in 0..data.len() / (rows * cols).max(1) {
        let base = item * rows * cols;
        for row in 0..rows {
            for col in 0..cols {
                out[base + col + cols * row] = data[base + row + rows * col].conj();
            }
        }
    }
    out
}

/// The owned outputs placed as `placement` places them, widened.
fn placed(
    op: DenseFactorization,
    owned: &[DenseTensor],
    placement: FactorPlacement,
) -> Vec<Vec<Complex64>> {
    let widen = |tensor: &DenseTensor| -> Vec<Complex64> {
        match tensor.dtype() {
            DenseDType::F32 => f32::slice(tensor).iter().map(|v| v.to_c64()).collect(),
            DenseDType::F64 => f64::slice(tensor).iter().map(|v| v.to_c64()).collect(),
            DenseDType::C32 => Complex32::slice(tensor)
                .iter()
                .map(|v| v.to_c64())
                .collect(),
            _ => Complex64::slice(tensor).to_vec(),
        }
    };
    let mut outputs: Vec<_> = owned.iter().map(widen).collect();
    if placement == FactorPlacement::Adjoint {
        let last = outputs.len() - 1;
        for (index, tensor) in owned.iter().enumerate() {
            if matches!(op, DenseFactorization::Svd | DenseFactorization::SvdFull) && index == 1 {
                continue;
            }
            let shape = tensor.shape();
            outputs[index] = adjoint_items(&outputs[index], shape[0], shape[1]);
        }
        outputs.swap(0, last);
    }
    outputs
}

/// Deterministic entries of an `m x n x batch` input; with `hermitian`,
/// each square item is `X + X^H`.
fn input_data<T: Elem>(shape: &[usize], hermitian: bool, seed: usize) -> Vec<T> {
    let (m, n) = (shape[0], shape[1]);
    let item = (m * n).max(1);
    let raw = |index: usize| {
        let x = ((index * 7 + seed * 13) % 17) as f64 / 17.0 - 0.4;
        let y = ((index * 5 + seed * 3) % 11) as f64 / 11.0 - 0.5;
        Complex64::new(x, y)
    };
    (0..shape.iter().product::<usize>())
        .map(|index| {
            if !hermitian {
                return T::make(raw(index));
            }
            let (base, local) = (index - index % item, index % item);
            let (row, col) = (local % m, local / m);
            T::make(raw(index) + raw(base + col + m * row).conj())
        })
        .collect()
}

mod native {
    use super::*;
    use crate::tests::block_svd::{engine, policies};

    /// Purpose: on the native provider, each input's destinations receive
    /// exactly the outputs of the native owned batch (bit for bit, since
    /// both run the same provider item on the same lane width), and under
    /// `Adjoint` exactly their conjugate transposes in reversed factor
    /// order with the spectrum unchanged; for every scalar, op, engine width
    /// and batch policy, over unequal rectangular blocks, a two-item input
    /// and empty extents. The owned batch is checked against independent
    /// constructions in `block_svd` and `block_qr`, and owned LQ, full QR
    /// and the QR null basis by their properties on a complex input in
    /// `executor`, so a destination LQ whose transpose conjugated fails here
    /// for complex scalars.
    fn destinations_match_owned<T: Elem>() {
        destinations_match_owned_in::<T, T>(&[
            (DenseFactorization::Qr, FactorPlacement::AsComputed),
            (DenseFactorization::Qr, FactorPlacement::Adjoint),
            (DenseFactorization::Lq, FactorPlacement::AsComputed),
            (DenseFactorization::QrFull, FactorPlacement::AsComputed),
            (DenseFactorization::QrNull, FactorPlacement::AsComputed),
            (DenseFactorization::Svd, FactorPlacement::AsComputed),
            (DenseFactorization::Svd, FactorPlacement::Adjoint),
            (DenseFactorization::SvdFull, FactorPlacement::AsComputed),
            (DenseFactorization::SvdFull, FactorPlacement::Adjoint),
            (DenseFactorization::SvdVals, FactorPlacement::AsComputed),
            (DenseFactorization::Eigh, FactorPlacement::AsComputed),
            (DenseFactorization::EighVals, FactorPlacement::AsComputed),
        ]);
        destinations_match_owned_in::<T, T::Eig>(&[
            (DenseFactorization::Eig, FactorPlacement::AsComputed),
            (DenseFactorization::EigVals, FactorPlacement::AsComputed),
        ]);
    }

    /// [`destinations_match_owned`] for the `cases` whose factors have the
    /// scalar `F`.
    fn destinations_match_owned_in<T: Elem, F: Elem>(
        cases: &[(DenseFactorization, FactorPlacement)],
    ) {
        let shapes: &[&[usize]] = &[&[5, 3], &[2, 4], &[3, 2, 2], &[4, 4], &[2, 0], &[3, 2, 0]];
        let square: &[&[usize]] = &[&[4, 4], &[2, 2], &[3, 3, 2], &[1, 1], &[0, 0], &[2, 2, 0]];
        for (threads, policy) in policies() {
            let mut engine = engine(threads, policy);
            for &(op, placement) in cases {
                use DenseFactorization::{Eig, EigVals, Eigh, EighVals};
                let hermitian = matches!(op, Eigh | EighVals);
                let shapes = if hermitian || matches!(op, Eig | EigVals) {
                    square
                } else {
                    shapes
                };
                let data: Vec<Vec<T>> = shapes
                    .iter()
                    .enumerate()
                    .map(|(seed, shape)| input_data::<T>(shape, hermitian, seed))
                    .collect();
                let layouts: Vec<_> = shapes.iter().map(|shape| strides(shape)).collect();
                let inputs: Vec<_> = data
                    .iter()
                    .zip(shapes)
                    .zip(&layouts)
                    .map(|((data, shape), strides)| {
                        T::read(DenseView::new(data, shape, strides, 0).unwrap())
                    })
                    .collect();
                let owned =
                    factorize_all(&mut DefaultDenseExecutor::new(), &mut engine, op, &inputs)
                        .unwrap();
                let mut buffers: Vec<Buffers<F>> = shapes
                    .iter()
                    .map(|shape| Buffers::new(op, dest_shapes(op, shape, placement), 7.0))
                    .collect();
                let mut dests: Vec<_> = buffers.iter_mut().map(|b| b.dest(op, placement)).collect();
                let mut delivered = Vec::new();
                DefaultDenseExecutor::new()
                    .factorize_batch_into(
                        &mut engine,
                        op,
                        &inputs,
                        &mut dests,
                        &mut |index, _, outcome| {
                            delivered.push((index, outcome));
                            Ok(())
                        },
                    )
                    .unwrap();
                drop(dests);
                assert_eq!(
                    delivered,
                    (0..shapes.len()).map(|i| (i, Ok(()))).collect::<Vec<_>>()
                );
                for (index, buffers) in buffers.iter().enumerate() {
                    assert_eq!(
                        buffers.widened(op),
                        placed(op, &owned[index], placement),
                        "{op:?} {placement:?} input {index}, {threads} threads, {policy:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn native_destinations_match_the_owned_batch_f32() {
        destinations_match_owned::<f32>();
    }

    #[test]
    fn native_destinations_match_the_owned_batch_f64() {
        destinations_match_owned::<f64>();
    }

    #[test]
    fn native_destinations_match_the_owned_batch_c32() {
        destinations_match_owned::<Complex32>();
    }

    #[test]
    fn native_destinations_match_the_owned_batch_c64() {
        destinations_match_owned::<Complex64>();
    }

    /// Purpose: full QR and the QR null basis of strided transposed reads
    /// (the extents and strides of a column-major block swapped, no copy),
    /// over unequal wide, tall and square blocks on separate native lanes
    /// (`Outer`, four threads): per block `Q R = X^T` with `Q` unitary and
    /// `R` upper trapezoidal, and `N` orthonormal with `N^H X^T = 0`.
    fn transposed_reads_hold_the_qr_laws<T: Elem>() {
        let tol = 1.0e-12;
        let mut engine = engine(
            4,
            tcontract_exec::BatchPolicy::new(tcontract_exec::BatchStrategy::Outer),
        );
        // Stored `X` shapes; each read is the `n x m` transpose.
        let stored: &[[usize; 2]] = &[[5, 3], [2, 4], [3, 3], [1, 4]];
        let data: Vec<Vec<T>> = stored
            .iter()
            .enumerate()
            .map(|(seed, shape)| input_data::<T>(shape, false, seed))
            .collect();
        let read_shapes: Vec<[usize; 2]> = stored.iter().map(|&[m, n]| [n, m]).collect();
        let read_strides: Vec<[usize; 2]> = stored.iter().map(|&[m, _]| [m, 1]).collect();
        let inputs: Vec<_> = data
            .iter()
            .zip(&read_shapes)
            .zip(&read_strides)
            .map(|((data, shape), strides)| {
                T::read(DenseView::new(data, shape, strides, 0).unwrap())
            })
            .collect();
        // `X^T` entry `(row, col)` is `X[col, row]`.
        let xt = |index: usize, row: usize, col: usize| {
            data[index][col + stored[index][0] * row].to_c64()
        };
        for op in [DenseFactorization::QrFull, DenseFactorization::QrNull] {
            let mut buffers: Vec<Buffers<T>> = read_shapes
                .iter()
                .map(|shape| {
                    Buffers::new(op, dest_shapes(op, shape, FactorPlacement::AsComputed), 7.0)
                })
                .collect();
            let mut dests: Vec<_> = buffers
                .iter_mut()
                .map(|b| b.dest(op, FactorPlacement::AsComputed))
                .collect();
            let mut delivered = Vec::new();
            DefaultDenseExecutor::new()
                .factorize_batch_into(
                    &mut engine,
                    op,
                    &inputs,
                    &mut dests,
                    &mut |index, _, outcome| {
                        delivered.push((index, outcome));
                        Ok(())
                    },
                )
                .unwrap();
            drop(dests);
            assert_eq!(
                delivered,
                (0..stored.len()).map(|i| (i, Ok(()))).collect::<Vec<_>>()
            );
            for (index, (buffers, &[rows, cols])) in buffers.iter().zip(&read_shapes).enumerate() {
                let outputs = buffers.widened(op);
                let gram = |a: &[Complex64], width: usize| {
                    for i in 0..width {
                        for j in 0..width {
                            let dot: Complex64 = (0..rows)
                                .map(|r| a[r + rows * i].conj() * a[r + rows * j])
                                .sum();
                            let want = Complex64::new(f64::from(u8::from(i == j)), 0.0);
                            assert!(
                                (dot - want).norm() < tol,
                                "{op:?} block {index}: not orthonormal"
                            );
                        }
                    }
                };
                if op == DenseFactorization::QrFull {
                    let (q, r) = (&outputs[0], &outputs[1]);
                    gram(q, rows);
                    for row in 0..rows {
                        for col in 0..cols {
                            let qr: Complex64 = (0..rows)
                                .map(|j| q[row + rows * j] * r[j + rows * col])
                                .sum();
                            assert!(
                                (qr - xt(index, row, col)).norm() < tol,
                                "{op:?} block {index}: Q R != X^T"
                            );
                            if row > col {
                                assert_eq!(r[row + rows * col], Complex64::new(0.0, 0.0));
                            }
                        }
                    }
                } else {
                    let null = &outputs[0];
                    let width = rows - rows.min(cols);
                    assert_eq!(null.len(), rows * width);
                    gram(null, width);
                    for k in 0..width {
                        for col in 0..cols {
                            let dot: Complex64 = (0..rows)
                                .map(|r| null[r + rows * k].conj() * xt(index, r, col))
                                .sum();
                            assert!(dot.norm() < tol, "{op:?} block {index}: N^H X^T != 0");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn native_transposed_reads_hold_the_qr_laws_f64() {
        transposed_reads_hold_the_qr_laws::<f64>();
    }

    #[test]
    fn native_transposed_reads_hold_the_qr_laws_c64() {
        transposed_reads_hold_the_qr_laws::<Complex64>();
    }

    /// Purpose: the full SVD of unequal tall, wide and square blocks on
    /// separate native lanes (`Outer`, four threads): per block
    /// `U S Vh = X` with `U` (`m x m`) and `Vh` (`n x n`) unitary and `S`
    /// non-negative and non-increasing.
    fn full_svd_lanes_hold_the_svd_laws<T: Elem>() {
        let tol = 1.0e-12;
        let mut engine = engine(
            4,
            tcontract_exec::BatchPolicy::new(tcontract_exec::BatchStrategy::Outer),
        );
        let op = DenseFactorization::SvdFull;
        let shapes: &[[usize; 2]] = &[[5, 3], [2, 4], [3, 3], [1, 4]];
        let data: Vec<Vec<T>> = shapes
            .iter()
            .enumerate()
            .map(|(seed, shape)| input_data::<T>(shape, false, seed))
            .collect();
        let layouts: Vec<_> = shapes.iter().map(|shape| strides(shape)).collect();
        let inputs: Vec<_> = data
            .iter()
            .zip(shapes)
            .zip(&layouts)
            .map(|((data, shape), strides)| {
                T::read(DenseView::new(data, shape, strides, 0).unwrap())
            })
            .collect();
        let mut buffers: Vec<Buffers<T>> = shapes
            .iter()
            .map(|shape| Buffers::new(op, dest_shapes(op, shape, FactorPlacement::AsComputed), 7.0))
            .collect();
        let mut dests: Vec<_> = buffers
            .iter_mut()
            .map(|b| b.dest(op, FactorPlacement::AsComputed))
            .collect();
        let mut delivered = Vec::new();
        DefaultDenseExecutor::new()
            .factorize_batch_into(
                &mut engine,
                op,
                &inputs,
                &mut dests,
                &mut |index, _, outcome| {
                    delivered.push((index, outcome));
                    Ok(())
                },
            )
            .unwrap();
        drop(dests);
        assert_eq!(
            delivered,
            (0..shapes.len()).map(|i| (i, Ok(()))).collect::<Vec<_>>()
        );
        for (index, (buffers, &[m, n])) in buffers.iter().zip(shapes).enumerate() {
            let k = m.min(n);
            let outputs = buffers.widened(op);
            let (u, s, vh) = (&outputs[0], &outputs[1], &outputs[2]);
            assert_eq!(
                (u.len(), s.len(), vh.len()),
                (m * m, k, n * n),
                "block {index}: output sizes"
            );
            for i in 0..k {
                assert!(s[i].im == 0.0 && s[i].re >= 0.0, "block {index}: S sign");
                assert!(i == 0 || s[i - 1].re >= s[i].re, "block {index}: S order");
            }
            for i in 0..m {
                for j in 0..m {
                    let dot: Complex64 = (0..m).map(|r| u[r + m * i].conj() * u[r + m * j]).sum();
                    let want = Complex64::new(f64::from(u8::from(i == j)), 0.0);
                    assert!((dot - want).norm() < tol, "block {index}: U not unitary");
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let dot: Complex64 = (0..n).map(|c| vh[i + n * c] * vh[j + n * c].conj()).sum();
                    let want = Complex64::new(f64::from(u8::from(i == j)), 0.0);
                    assert!((dot - want).norm() < tol, "block {index}: Vh not unitary");
                }
            }
            for row in 0..m {
                for col in 0..n {
                    let usv: Complex64 = (0..k)
                        .map(|p| u[row + m * p] * s[p] * vh[p + n * col])
                        .sum();
                    let x = data[index][row + m * col].to_c64();
                    assert!((usv - x).norm() < tol, "block {index}: U S Vh != X");
                }
            }
        }
    }

    #[test]
    fn native_full_svd_lanes_hold_the_svd_laws_f64() {
        full_svd_lanes_hold_the_svd_laws::<f64>();
    }

    #[test]
    fn native_full_svd_lanes_hold_the_svd_laws_c64() {
        full_svd_lanes_hold_the_svd_laws::<Complex64>();
    }

    /// Runs one native inverse batch of the column-major square `blocks` on
    /// separate lanes (`Outer`, four threads) and returns each delivered
    /// outcome with the block's widened destination.
    fn inverse_batch<T: Elem>(
        blocks: &[Vec<T>],
        orders: &[usize],
    ) -> Vec<(usize, Result<(), FactorFailure>, Vec<Complex64>)> {
        let mut engine = engine(
            4,
            tcontract_exec::BatchPolicy::new(tcontract_exec::BatchStrategy::Outer),
        );
        let op = DenseFactorization::Inv;
        let shapes: Vec<[usize; 2]> = orders.iter().map(|&n| [n, n]).collect();
        let layouts: Vec<_> = shapes.iter().map(|shape| strides(shape)).collect();
        let inputs: Vec<_> = blocks
            .iter()
            .zip(&shapes)
            .zip(&layouts)
            .map(|((data, shape), strides)| {
                T::read(DenseView::new(data, shape, strides, 0).unwrap())
            })
            .collect();
        let mut buffers: Vec<Buffers<T>> = shapes
            .iter()
            .map(|shape| Buffers::new(op, dest_shapes(op, shape, FactorPlacement::AsComputed), 7.0))
            .collect();
        let mut dests: Vec<_> = buffers
            .iter_mut()
            .map(|b| b.dest(op, FactorPlacement::AsComputed))
            .collect();
        let mut delivered = Vec::new();
        DefaultDenseExecutor::new()
            .factorize_batch_into(
                &mut engine,
                op,
                &inputs,
                &mut dests,
                &mut |index, _, outcome| {
                    delivered.push((index, outcome));
                    Ok(())
                },
            )
            .unwrap();
        drop(dests);
        assert_eq!(delivered.len(), blocks.len());
        delivered
            .into_iter()
            .zip(&buffers)
            .map(|((index, outcome), buffers)| (index, outcome, buffers.widened(op).swap_remove(0)))
            .collect()
    }

    /// Purpose: the native inverse of unequal square blocks on separate
    /// lanes: per block `X Y = I` and `Y X = I`; and a singular block is
    /// that block's solver failure, exactly the per-matrix `solve_into`
    /// error of `X Y = I`, while the blocks around it are still solved.
    fn inverse_lanes_hold_the_inverse_laws<T: Elem>() {
        let tol = 1.0e-10;
        let orders = [4usize, 1, 3, 2];
        // Diagonally dominant, so every block is well conditioned.
        let blocks: Vec<Vec<T>> = orders
            .iter()
            .enumerate()
            .map(|(seed, &n)| {
                let mut data = input_data::<T>(&[n, n], false, seed);
                for diagonal in 0..n {
                    let value = data[diagonal * (n + 1)].to_c64();
                    data[diagonal * (n + 1)] = T::make(value + Complex64::new(3.0, 0.0));
                }
                data
            })
            .collect();
        let solved = inverse_batch(&blocks, &orders);
        for ((index, outcome, y), (x, &n)) in solved.iter().zip(blocks.iter().zip(&orders)) {
            assert_eq!(*outcome, Ok(()), "block {index}");
            assert_eq!(y.len(), n * n, "block {index}: output size");
            let x: Vec<Complex64> = x.iter().map(|value| value.to_c64()).collect();
            for row in 0..n {
                for col in 0..n {
                    let want = Complex64::new(f64::from(u8::from(row == col)), 0.0);
                    let xy: Complex64 = (0..n).map(|p| x[row + n * p] * y[p + n * col]).sum();
                    let yx: Complex64 = (0..n).map(|p| y[row + n * p] * x[p + n * col]).sum();
                    assert!((xy - want).norm() < tol, "block {index}: X Y != I");
                    assert!((yx - want).norm() < tol, "block {index}: Y X != I");
                }
            }
        }

        // `[[1, 2], [2, 4]]`: partial pivoting leaves an exactly zero pivot.
        let singular: Vec<T> = [1.0, 2.0, 2.0, 4.0]
            .map(|value| T::make(Complex64::new(value, 0.0)))
            .to_vec();
        let one = vec![T::make(Complex64::new(2.0, 0.0))];
        let identity: Vec<T> = [1.0, 0.0, 0.0, 1.0]
            .map(|value| T::make(Complex64::new(value, 0.0)))
            .to_vec();
        let mut scratch = identity.clone();
        let expected = DefaultDenseExecutor::new()
            .solve_into(
                &mut CpuEngine::serial(),
                T::read(DenseView::new(&singular, &[2, 2], &[1, 2], 0).unwrap()),
                T::read(DenseView::new(&identity, &[2, 2], &[1, 2], 0).unwrap()),
                T::write(DenseViewMut::new(&mut scratch, &[2, 2], &[1, 2], 0).unwrap()),
            )
            .unwrap_err();
        assert!(matches!(expected, DenseError::NumericalFailure { .. }));
        let outcomes: Vec<_> = inverse_batch(&[one.clone(), singular, one], &[1, 2, 1])
            .into_iter()
            .map(|(index, outcome, _)| (index, outcome))
            .collect();
        assert_eq!(
            outcomes,
            vec![
                (0, Ok(())),
                (1, Err(FactorFailure::Solver(expected))),
                (2, Ok(()))
            ]
        );
    }

    /// Purpose: the native inverse's failure of each tenferro route is the
    /// per-matrix `solve_into(A, I)` error in full: a singular rank-two
    /// input (the direct `solve_read_into` route), a batch holding a
    /// singular item, a rank-one input and a rank-two input with a zero
    /// extent (all on the `solve_read` fallback).
    #[test]
    fn native_inverse_errors_match_the_per_matrix_solve() {
        let cases: [(Vec<f64>, Vec<usize>, Vec<usize>); 4] = [
            (vec![1.0, 2.0, 2.0, 4.0], vec![2, 2], vec![2, 2]),
            (
                vec![2.0, 0.0, 0.0, 3.0, 1.0, 2.0, 2.0, 4.0],
                vec![2, 2, 2],
                vec![2, 2, 2],
            ),
            (vec![1.0, 2.0], vec![2], vec![2, 2]),
            (vec![], vec![2, 0], vec![2, 2]),
        ];
        for (data, shape, out_shape) in cases {
            let input_strides = strides(&shape);
            let out_strides = strides(&out_shape);
            let read = || DenseRead::F64(DenseView::new(&data, &shape, &input_strides, 0).unwrap());
            let mut identity = vec![0.0_f64; out_shape.iter().product()];
            for item in identity.as_chunks_mut::<4>().0 {
                item[0] = 1.0;
                item[3] = 1.0;
            }
            let mut out = identity.clone();
            let expected = DefaultDenseExecutor::new()
                .solve_into(
                    &mut CpuEngine::serial(),
                    read(),
                    DenseRead::F64(DenseView::new(&identity, &out_shape, &out_strides, 0).unwrap()),
                    DenseWrite::F64(
                        DenseViewMut::new(&mut out, &out_shape, &out_strides, 0).unwrap(),
                    ),
                )
                .unwrap_err();
            let mut dest_data = vec![7.0_f64; out_shape.iter().product()];
            let mut dests = vec![FactorDest::new(
                [
                    Some(DenseWrite::F64(
                        DenseViewMut::new(&mut dest_data, &out_shape, &out_strides, 0).unwrap(),
                    )),
                    None,
                    None,
                ],
                FactorPlacement::AsComputed,
            )];
            let mut delivered = Vec::new();
            DefaultDenseExecutor::new()
                .factorize_batch_into(
                    &mut engine(
                        4,
                        tcontract_exec::BatchPolicy::new(tcontract_exec::BatchStrategy::Outer),
                    ),
                    DenseFactorization::Inv,
                    &[read()],
                    &mut dests,
                    &mut |index, _, outcome| {
                        delivered.push((index, outcome));
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(
                delivered,
                vec![(0, Err(FactorFailure::Solver(expected)))],
                "{shape:?}"
            );
        }
    }

    #[test]
    fn native_inverse_lanes_hold_the_inverse_laws_f64() {
        inverse_lanes_hold_the_inverse_laws::<f64>();
    }

    #[test]
    fn native_inverse_lanes_hold_the_inverse_laws_c64() {
        inverse_lanes_hold_the_inverse_laws::<Complex64>();
    }

    /// The allocation calls of one native batch of `blocks` copies of an
    /// `8 x 8` input of `T` on four threads split into two lanes: the
    /// lanes' buffer setups (summed once per lane), every block's solve
    /// outside its dependency products (provider call included), and the
    /// products' calls summed over the blocks, observed at their own sites
    /// on the lane threads; scheduler and route metadata are outside all.
    fn owner_calls<T: Elem>(
        op: DenseFactorization,
        placement: FactorPlacement,
        blocks: usize,
    ) -> (usize, u64, Vec<Option<u64>>, u64) {
        use crate::block_kernel::factor::owners;
        let split = tcontract_exec::BatchPolicy::new(tcontract_exec::BatchStrategy::Split {
            lanes: std::num::NonZeroUsize::new(2).unwrap(),
        });
        let mut engine = engine(4, split);
        let shape = [8usize, 8];
        let hermitian = matches!(
            op,
            DenseFactorization::Eigh | DenseFactorization::ExpViaEigh
        );
        let item = input_data::<T>(&shape, hermitian, 1);
        let data: Vec<T> = (0..blocks).flat_map(|_| item.iter().copied()).collect();
        let layout = strides(&shape);
        let inputs: Vec<_> = data
            .as_chunks::<64>()
            .0
            .iter()
            .map(|chunk| T::read(DenseView::new(chunk, &shape, &layout, 0).unwrap()))
            .collect();
        let mut buffers: Vec<Buffers<T>> = (0..blocks)
            .map(|_| Buffers::new(op, dest_shapes(op, &shape, placement), 0.0))
            .collect();
        let mut dests: Vec<_> = buffers.iter_mut().map(|b| b.dest(op, placement)).collect();
        if op == DenseFactorization::Solve {
            // Every block solved against itself.
            for (dest, &a) in dests.iter_mut().zip(&inputs) {
                *dest = std::mem::replace(dest, FactorDest::new([None, None, None], placement))
                    .with_divisor(a);
            }
        }
        let mut run = || {
            DefaultDenseExecutor::new()
                .factorize_batch_into(
                    &mut engine,
                    op,
                    &inputs,
                    &mut dests,
                    &mut |_, _, outcome| outcome.map_err(FactorFailure::into_error),
                )
                .unwrap()
        };
        // A new pool resolves its thread placement in the first solve of each
        // team width and keeps it, so the measured batch is the second.
        run();
        let mark = owners::mark();
        run();
        let start = data.as_ptr() as usize;
        let records = owners::within(mark, start..start + std::mem::size_of_val(&data[..]));
        assert_eq!(records.len(), blocks);
        let mut lanes = std::collections::BTreeMap::new();
        for record in &records {
            lanes.insert(record.lane, record.setup.unwrap());
        }
        (
            lanes.len(),
            lanes.values().sum(),
            records.iter().map(|record| record.solve).collect(),
            records.iter().map(|record| record.products).sum(),
        )
    }

    /// Purpose: on lanes of a multi-lane engine, the destination batch's
    /// provider workspace and temporary factor and spectrum scratch are
    /// allocated per lane, never per block: no block's solve allocates
    /// (provider call included), and a batch of twice the blocks at the
    /// same width sets its lanes up with exactly as many allocation calls;
    /// for every scalar, op, and the adjoint placement. A polar or
    /// exponential job's products allocate nothing either where tcontract has its native GEMM
    /// kernels; elsewhere faer may allocate a packing buffer per product
    /// (tensor4all/faer#402), which is the dependency's, not a symtn owner.
    fn owners_do_not_grow<T: Elem>() {
        let cases = [
            (DenseFactorization::Qr, FactorPlacement::AsComputed),
            (DenseFactorization::Qr, FactorPlacement::Adjoint),
            (DenseFactorization::Lq, FactorPlacement::AsComputed),
            (DenseFactorization::Svd, FactorPlacement::AsComputed),
            (DenseFactorization::Svd, FactorPlacement::Adjoint),
            (DenseFactorization::SvdFull, FactorPlacement::AsComputed),
            (DenseFactorization::SvdFull, FactorPlacement::Adjoint),
            (DenseFactorization::Eigh, FactorPlacement::AsComputed),
            (DenseFactorization::LeftPolar, FactorPlacement::AsComputed),
            (DenseFactorization::RightPolar, FactorPlacement::AsComputed),
            (DenseFactorization::ExpViaEigh, FactorPlacement::AsComputed),
            (DenseFactorization::ExpViaPade, FactorPlacement::AsComputed),
            (DenseFactorization::Inv, FactorPlacement::AsComputed),
            (DenseFactorization::Solve, FactorPlacement::AsComputed),
        ];
        for (op, placement) in cases {
            let (small_lanes, small_setup, small_solves, small_products) =
                owner_calls::<T>(op, placement, 4);
            let (large_lanes, large_setup, large_solves, large_products) =
                owner_calls::<T>(op, placement, 8);
            assert_eq!((small_lanes, large_lanes), (2, 2), "{op:?} {placement:?}");
            assert_eq!(small_setup, large_setup, "{op:?} {placement:?} lane setup");
            assert!(
                small_solves
                    .iter()
                    .chain(&large_solves)
                    .all(|&calls| calls == Some(0)),
                "{op:?} {placement:?} solves: {small_solves:?} {large_solves:?}"
            );
            if native_gemm_kernel() {
                assert_eq!(
                    (small_products, large_products),
                    (0, 0),
                    "{op:?} {placement:?} products"
                );
            }
        }
    }

    /// Whether tcontract's GEMM runs its native packing kernels here (x86_64
    /// with AVX-512, or AVX2 and FMA), which reuse a per-thread slab instead
    /// of allocating per product.
    fn native_gemm_kernel() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::is_x86_feature_detected!("avx512f")
                || std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    #[test]
    fn lane_owners_do_not_grow_with_blocks() {
        owners_do_not_grow::<f32>();
        owners_do_not_grow::<f64>();
        owners_do_not_grow::<Complex32>();
        owners_do_not_grow::<Complex64>();
    }

    /// Purpose: the native destination batch keeps the owned batch's
    /// admission: each admitted input's failure is its own `Solver`
    /// outcome, delivered in order to a sink that accepts it; a pre-entry
    /// refusal is delivered after the admitted prefix and later inputs are
    /// not; a rank refusal precedes the zero-extent shortcut; an
    /// empty batch delivers nothing; a sink error stops delivery; and an
    /// engine that refuses entry is the batch's own error, nothing
    /// delivered.
    #[test]
    fn native_destination_batch_keeps_the_owned_admission() {
        let good = [1.0_f64, 2.0, 3.0, 4.0];
        let nan = [1.0_f64, f64::NAN, 3.0, 4.0];
        let ints = [1_i32, 2, 3, 4];
        let ok = DenseRead::F64(DenseView::new(&good, &[2, 2], &[1, 2], 0).unwrap());
        let non_finite = DenseRead::F64(DenseView::new(&nan, &[2, 2], &[1, 2], 0).unwrap());
        let integer = DenseRead::I32(DenseView::new(&ints, &[2, 2], &[1, 2], 0).unwrap());
        let rank_one = DenseRead::F64(DenseView::new(&good, &[4], &[1], 0).unwrap());
        let empty_rank_one = DenseRead::F64(DenseView::new(&[] as &[f64], &[0], &[1], 0).unwrap());
        let op = DenseFactorization::Svd;
        let run = |engine: &mut CpuEngine, inputs: &[DenseRead<'_>], stop: Option<usize>| {
            let mut buffers: Vec<Buffers<f64>> = inputs
                .iter()
                .map(|_| {
                    Buffers::new(
                        op,
                        dest_shapes(op, &[2, 2], FactorPlacement::AsComputed),
                        0.0,
                    )
                })
                .collect();
            let mut dests: Vec<_> = buffers
                .iter_mut()
                .map(|b| b.dest(op, FactorPlacement::AsComputed))
                .collect();
            let mut delivered = Vec::new();
            let result = DefaultDenseExecutor::new().factorize_batch_into(
                engine,
                op,
                inputs,
                &mut dests,
                &mut |index, _, outcome| {
                    delivered.push((index, outcome));
                    if stop == Some(index) {
                        return Err(DenseError::OutOfBounds);
                    }
                    Ok(())
                },
            );
            (delivered, result)
        };
        let per_call = |engine: &mut CpuEngine, input| {
            DefaultDenseExecutor::new().svd(engine, input).unwrap_err()
        };
        for (threads, policy) in policies() {
            let mut engine = engine(threads, policy);
            let (delivered, result) = run(
                &mut engine,
                &[rank_one, ok, non_finite, empty_rank_one],
                None,
            );
            assert_eq!(result, Ok(()));
            let expected = vec![
                (
                    0,
                    Err(FactorFailure::Solver(per_call(&mut engine, rank_one))),
                ),
                (1, Ok(())),
                (
                    2,
                    Err(FactorFailure::Solver(per_call(&mut engine, non_finite))),
                ),
                (
                    3,
                    Err(FactorFailure::Solver(per_call(&mut engine, empty_rank_one))),
                ),
            ];
            assert_eq!(delivered, expected, "{threads} threads, {policy:?}");

            let (delivered, result) = run(&mut engine, &[ok, integer, ok], None);
            assert_eq!(result, Ok(()));
            assert_eq!(
                delivered,
                vec![
                    (0, Ok(())),
                    (
                        1,
                        Err(FactorFailure::Solver(per_call(&mut engine, integer)))
                    )
                ]
            );

            let (delivered, result) = run(&mut engine, &[ok, ok, ok], Some(1));
            assert_eq!(result, Err(DenseError::OutOfBounds));
            assert_eq!(delivered.len(), 2);

            assert_eq!(run(&mut engine, &[], None), (vec![], Ok(())));
        }

        let mut broken = engine(
            4,
            tcontract_exec::BatchPolicy::new(tcontract_exec::BatchStrategy::Outer),
        );
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            crate::block_kernel::driver::drive(
                &mut broken,
                &crate::tests::block_svd::PanicsAt(0),
                &mut [(); 2],
                &mut crate::lanes::LaneTables::default(),
            )
        }));
        assert!(unwound.is_err() && broken.is_broken());
        let (delivered, result) = run(&mut broken, &[ok, ok], None);
        assert!(delivered.is_empty());
        assert_eq!(result.unwrap_err(), per_call(&mut broken, ok));
    }
}

/// Two `3 x 2` QR inputs over `data`.
fn qr_inputs(data: &[f64]) -> [DenseRead<'_>; 2] {
    let view = || DenseRead::F64(DenseView::new(data, &[3, 2], &[1, 3], 0).unwrap());
    [view(), view()]
}

/// Purpose: a batch is validated whole before any input is solved or any
/// destination written: a valid first destination followed by an invalid
/// one (count, missing output, dtype, shape, non-compact layout, an adjoint
/// placement the op does not have) is refused with its typed variant, every
/// destination keeps its sentinel, and the native lanes never run.
#[test]
fn destinations_are_validated_whole_before_any_solve() {
    for op in [
        DenseFactorization::Qr,
        DenseFactorization::Lq,
        DenseFactorization::QrFull,
        DenseFactorization::QrNull,
        DenseFactorization::LeftPolar,
    ] {
        refuses_invalid_destinations(op);
    }
    no_adjoint_placement();
    real_destinations_of_general_eig();
}

/// [`destinations_are_validated_whole_before_any_solve`] for the QR-family
/// `op` (QR, LQ, full QR or the null basis) or left polar on `3 x 2`
/// inputs.
fn refuses_invalid_destinations(op: DenseFactorization) {
    let engine = &mut CpuEngine::serial();
    let data = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 7.0];
    let inputs = qr_inputs(&data);
    let qr_shapes = || dest_shapes(op, &[3, 2], FactorPlacement::AsComputed);
    // The first output's shape, and a shape it must not have.
    let first_shape = qr_shapes()[0].clone();
    let first_len = first_shape.iter().product::<usize>();
    let first_strides = strides(&first_shape);
    let mut wrong_shape = qr_shapes();
    wrong_shape[0][1] += 1;
    let mut f32_q = vec![7.0_f32; first_len];
    type Check = fn(&DenseError) -> bool;
    let cases: [(&str, Check); 5] = [
        ("count", |e| matches!(e, DenseError::ShapeMismatch { .. })),
        ("missing output", |e| {
            matches!(e, DenseError::ShapeMismatch { .. })
        }),
        ("dtype", |e| matches!(e, DenseError::DTypeMismatch { .. })),
        ("shape", |e| matches!(e, DenseError::ShapeMismatch { .. })),
        ("layout", |e| matches!(e, DenseError::ShapeMismatch { .. })),
    ];
    for (case, is_expected) in cases {
        let mut first: Buffers<f64> = Buffers::new(op, qr_shapes(), 7.0);
        let mut second: Buffers<f64> = Buffers::new(op, qr_shapes(), 7.0);
        let mut wide: Buffers<f64> = Buffers::new(op, wrong_shape.clone(), 7.0);
        let padded_strides = [1usize, first_shape[0] + 1];
        let mut padded = vec![7.0_f64; (first_shape[0] + 1) * first_shape[1]];
        let mut dests = vec![first.dest(op, FactorPlacement::AsComputed)];
        match case {
            "count" => {}
            "missing output" => {
                let mut dest = second.dest(op, FactorPlacement::AsComputed);
                dest.outputs_mut()[0] = None;
                dests.push(dest);
            }
            "dtype" => {
                let mut dest = second.dest(op, FactorPlacement::AsComputed);
                dest.outputs_mut()[0] = Some(DenseWrite::F32(
                    DenseViewMut::new(&mut f32_q, &first_shape, &first_strides, 0).unwrap(),
                ));
                dests.push(dest);
            }
            "shape" => dests.push(wide.dest(op, FactorPlacement::AsComputed)),
            _ => {
                let mut dest = second.dest(op, FactorPlacement::AsComputed);
                dest.outputs_mut()[0] = Some(DenseWrite::F64(
                    DenseViewMut::new(&mut padded, &first_shape, &padded_strides, 0).unwrap(),
                ));
                dests.push(dest);
            }
        }
        let mut sink =
            |_: usize,
             _: &mut FactorDest<'_>,
             _: Result<(), FactorFailure>|
             -> Result<(), DenseError> { panic!("a refused batch delivers nothing") };
        let error = DefaultDenseExecutor::new()
            .factorize_batch_into(engine, op, &inputs, &mut dests, &mut sink)
            .unwrap_err();
        drop(dests);
        assert!(is_expected(&error), "{op:?} {case}: {error:?}");
        for buffers in [&first, &second, &wide] {
            assert!(
                buffers.factors.iter().flatten().all(|&value| value == 7.0),
                "{case}"
            );
        }
        assert!(padded.iter().all(|&value| value == 7.0), "{case}");
        assert!(f32_q.iter().all(|&value| value == 7.0), "{case}");
    }
}

/// The outputs of a general eigendecomposition are complex, whatever the
/// input: destinations of a real input's own dtype are refused.
fn real_destinations_of_general_eig() {
    let engine = &mut CpuEngine::serial();
    let square = [2.0_f64, 0.0, 0.0, 3.0];
    let input = [DenseRead::F64(
        DenseView::new(&square, &[2, 2], &[1, 2], 0).unwrap(),
    )];
    for op in [DenseFactorization::Eig, DenseFactorization::EigVals] {
        let shapes = dest_shapes(op, &[2, 2], FactorPlacement::AsComputed);
        let mut buffers: Buffers<f64> = Buffers::new(op, shapes, 7.0);
        let mut dests = vec![buffers.dest(op, FactorPlacement::AsComputed)];
        let error = DefaultDenseExecutor::new()
            .factorize_batch_into(engine, op, &input, &mut dests, &mut |_, _, _| Ok(()))
            .unwrap_err();
        assert!(
            matches!(error, DenseError::DTypeMismatch { .. }),
            "{op:?}: {error:?}"
        );
        drop(dests);
        assert!(buffers.factors.iter().flatten().all(|&value| value == 7.0));
    }
}

/// Every op but QR and SVD refuses the adjoint placement.
fn no_adjoint_placement() {
    let engine = &mut CpuEngine::serial();
    let square = [2.0_f64, 0.0, 0.0, 3.0];
    let input = [DenseRead::F64(
        DenseView::new(&square, &[2, 2], &[1, 2], 0).unwrap(),
    )];
    for op in [
        DenseFactorization::Eigh,
        DenseFactorization::EighVals,
        DenseFactorization::SvdVals,
        DenseFactorization::Eig,
        DenseFactorization::EigVals,
        DenseFactorization::Lq,
        DenseFactorization::QrFull,
        DenseFactorization::QrNull,
        DenseFactorization::LeftPolar,
        DenseFactorization::RightPolar,
        DenseFactorization::ExpViaEigh,
        DenseFactorization::ExpViaPade,
        DenseFactorization::Inv,
    ] {
        let mut buffers: Buffers<f64> = Buffers::new(
            op,
            dest_shapes(op, &[2, 2], FactorPlacement::AsComputed),
            7.0,
        );
        let mut dests = vec![buffers.dest(op, FactorPlacement::Adjoint)];
        let error = DefaultDenseExecutor::new()
            .factorize_batch_into(engine, op, &input, &mut dests, &mut |_, _, _| Ok(()))
            .unwrap_err();
        assert!(
            matches!(error, DenseError::Unsupported { .. }),
            "{op:?}: {error:?}"
        );
        drop(dests);
        assert!(buffers.factors.iter().flatten().all(|&value| value == 7.0));
    }
}

/// Column-major `rows x cols` matrices widened to `Complex64`, the polar
/// oracle's arithmetic.
fn matmul(a: &[Complex64], b: &[Complex64], [rows, inner, cols]: [usize; 3]) -> Vec<Complex64> {
    let mut out = vec![Complex64::default(); rows * cols];
    for col in 0..cols {
        for k in 0..inner {
            for row in 0..rows {
                out[row + rows * col] += a[row + rows * k] * b[k + inner * col];
            }
        }
    }
    out
}

fn assert_matrix_close(actual: &[Complex64], expected: &[Complex64], tol: f64, what: &str) {
    let scale = expected.iter().fold(1.0_f64, |m, v| m.max(v.norm()));
    for (index, (x, y)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (x - y).norm() <= tol * scale,
            "{what} [{index}]: {x} vs {y}"
        );
    }
}

/// The polar laws of one item, from the definitions only: left
/// `A = W P` with `W^H W = I`, right `A = P Wh` with `Wh Wh^H = I`; `P`
/// exactly Hermitian with `P^2 = A^H A` (left) or `A A^H` (right) and
/// nonnegative Hermitian pivots.
fn assert_polar_item(
    left: bool,
    [m, n]: [usize; 2],
    a: &[Complex64],
    w: &[Complex64],
    p: &[Complex64],
    tol: f64,
    what: &str,
) {
    let order = if left { n } else { m };
    let a_h = adjoint_items(a, m, n);
    let w_h = adjoint_items(w, m, n);
    let identity: Vec<Complex64> = (0..order * order)
        .map(|i| Complex64::new(if i % (order + 1) == 0 { 1.0 } else { 0.0 }, 0.0))
        .collect();
    if left {
        assert_matrix_close(
            &matmul(w, p, [m, n, n]),
            a,
            tol,
            &format!("{what}: W P = A"),
        );
        assert_matrix_close(
            &matmul(&w_h, w, [n, m, n]),
            &identity,
            tol,
            &format!("{what}: W^H W"),
        );
        assert_matrix_close(
            &matmul(p, p, [n, n, n]),
            &matmul(&a_h, a, [n, m, n]),
            tol,
            &format!("{what}: P^2"),
        );
    } else {
        assert_matrix_close(
            &matmul(p, w, [m, m, n]),
            a,
            tol,
            &format!("{what}: P Wh = A"),
        );
        assert_matrix_close(
            &matmul(w, &w_h, [m, n, m]),
            &identity,
            tol,
            &format!("{what}: Wh Wh^H"),
        );
        assert_matrix_close(
            &matmul(p, p, [m, m, m]),
            &matmul(a, &a_h, [m, n, m]),
            tol,
            &format!("{what}: P^2"),
        );
    }
    for col in 0..order {
        for row in 0..order {
            assert_eq!(
                p[row + order * col],
                p[col + order * row].conj(),
                "{what}: P = P^H"
            );
        }
    }
    // Hermitian elimination: every pivot of a positive semidefinite `P` is
    // nonnegative.
    let mut reduced = p.to_vec();
    let scale = p.iter().fold(1.0_f64, |m, v| m.max(v.norm()));
    for k in 0..order {
        let pivot = reduced[k + order * k];
        assert!(pivot.re >= -tol * scale, "{what}: pivot {k} = {pivot}");
        if pivot.re <= tol * scale {
            continue;
        }
        for col in k + 1..order {
            for row in k + 1..order {
                let update = reduced[row + order * k] * reduced[k + order * col] / pivot;
                reduced[row + order * col] -= update;
            }
        }
    }
}

/// Each delivered input's index and outcome, in delivery order.
/// `threads` one-slot lanes, forced.
fn outer_engine(threads: usize) -> CpuEngine {
    let policy = tcontract_exec::BatchPolicy::new(tcontract_exec::BatchStrategy::Outer);
    super::block_svd::engine(threads, policy)
}

type Delivered = Vec<(usize, Result<(), FactorFailure>)>;

/// One destination batch of `op` over `shapes` with `data` on `engine`, each
/// outcome delivered to the returned list, the destinations returned.
fn run_batch_into<T: Elem>(
    engine: &mut dyn Engine,
    op: DenseFactorization,
    shapes: &[Vec<usize>],
    data: &[Vec<T>],
) -> (Delivered, Vec<Buffers<T>>) {
    run_batch_into_on(&mut DefaultDenseExecutor::new(), engine, op, shapes, data)
}

/// [`run_batch_into`] on `executor`.
fn run_batch_into_on<T: Elem>(
    executor: &mut dyn DenseExecutor,
    engine: &mut dyn Engine,
    op: DenseFactorization,
    shapes: &[Vec<usize>],
    data: &[Vec<T>],
) -> (Delivered, Vec<Buffers<T>>) {
    let layouts: Vec<_> = shapes.iter().map(|shape| strides(shape)).collect();
    let inputs: Vec<_> = data
        .iter()
        .zip(shapes)
        .zip(&layouts)
        .map(|((data, shape), strides)| T::read(DenseView::new(data, shape, strides, 0).unwrap()))
        .collect();
    let mut buffers: Vec<Buffers<T>> = shapes
        .iter()
        .map(|shape| {
            let shape = if shape.len() >= 2 {
                shape.clone()
            } else {
                vec![2, 2]
            };
            let mut buffers = Buffers::new(
                op,
                dest_shapes(op, &shape, FactorPlacement::AsComputed),
                7.0,
            );
            // A destination may start anywhere in its buffer.
            buffers.factors[0].insert(0, T::make(Complex64::new(7.0, 0.0)));
            buffers.offset = 1;
            buffers
        })
        .collect();
    let mut dests: Vec<_> = buffers
        .iter_mut()
        .map(|b| b.dest(op, FactorPlacement::AsComputed))
        .collect();
    let mut delivered = Vec::new();
    executor
        .factorize_batch_into(engine, op, &inputs, &mut dests, &mut |index, _, outcome| {
            delivered.push((index, outcome));
            Ok(())
        })
        .unwrap();
    drop(dests);
    (delivered, buffers)
}

/// Purpose: the default executor's polar destinations hold the polar laws
/// (independent of any SVD gauge) for every scalar, both directions,
/// square, rectangular and trailing-batch inputs of unequal size in one
/// batch, and the closed form of `A = R P0` (left) / `A = P0 R` (right) with
/// a rotation `R` and a positive definite `P0`; empty extents deliver
/// success and write nothing.
fn polar_laws<T: Elem>(tol: f64) {
    let engine = &mut CpuEngine::serial();
    let tall: &[&[usize]] = &[
        &[5, 3],
        &[3, 3],
        &[4, 2, 2],
        &[1, 1],
        &[3, 0],
        &[0, 0],
        &[2, 2, 0],
    ];
    for op in [
        DenseFactorization::LeftPolar,
        DenseFactorization::RightPolar,
    ] {
        let left = op == DenseFactorization::LeftPolar;
        let shapes: Vec<Vec<usize>> = tall
            .iter()
            .map(|shape| {
                let mut shape = shape.to_vec();
                if !left {
                    shape.swap(0, 1);
                }
                shape
            })
            .collect();
        let data: Vec<Vec<T>> = shapes
            .iter()
            .enumerate()
            .map(|(seed, shape)| input_data::<T>(shape, false, seed + 1))
            .collect();
        let (delivered, buffers) = run_batch_into(engine, op, &shapes, &data);
        assert_eq!(
            delivered,
            (0..shapes.len()).map(|i| (i, Ok(()))).collect::<Vec<_>>(),
            "{op:?}"
        );
        for ((shape, data), buffers) in shapes.iter().zip(&data).zip(&buffers) {
            let (m, n) = (shape[0], shape[1]);
            let items = shape[2..].iter().product::<usize>();
            let outputs = buffers.widened(op);
            let (w, p) = if left {
                (&outputs[0], &outputs[1])
            } else {
                (&outputs[1], &outputs[0])
            };
            let order = if left { n } else { m };
            let a: Vec<Complex64> = data.iter().map(|&v| v.to_c64()).collect();
            for item in 0..items {
                assert_polar_item(
                    left,
                    [m, n],
                    &a[item * m * n..][..m * n],
                    &w[item * m * n..][..m * n],
                    &p[item * order * order..][..order * order],
                    tol,
                    &format!("{op:?} {shape:?} item {item}"),
                );
            }
        }

        // R = [[0.6, -0.8], [0.8, 0.6]], P0 = [[2, 1], [1, 2]].
        let rotation = [0.6, 0.8, -0.8, 0.6].map(|v| T::make(Complex64::new(v, 0.0)));
        let positive = [2.0, 1.0, 1.0, 2.0].map(|v| T::make(Complex64::new(v, 0.0)));
        let widen = |m: &[T]| m.iter().map(|&v| v.to_c64()).collect::<Vec<_>>();
        let (r, p0) = (widen(&rotation), widen(&positive));
        let a = if left {
            matmul(&r, &p0, [2, 2, 2])
        } else {
            matmul(&p0, &r, [2, 2, 2])
        };
        let a: Vec<T> = a.into_iter().map(T::make).collect();
        let (_, buffers) = run_batch_into(engine, op, &[vec![2, 2]], &[a]);
        let outputs = buffers[0].widened(op);
        let (w, p) = if left {
            (&outputs[0], &outputs[1])
        } else {
            (&outputs[1], &outputs[0])
        };
        assert_matrix_close(w, &r, tol, &format!("{op:?} closed-form W"));
        assert_matrix_close(p, &p0, tol, &format!("{op:?} closed-form P"));
    }
}

#[test]
fn polar_destinations_hold_the_polar_laws() {
    polar_laws::<f32>(1.0e-4);
    polar_laws::<f64>(1.0e-12);
    polar_laws::<Complex32>(1.0e-4);
    polar_laws::<Complex64>(1.0e-12);
}

/// Purpose: the polar decompositions have only a destination form, and
/// each input's refusal is its own `Solver` outcome: the owned batch of
/// either executor refuses them with `Unsupported` before any solve; in a
/// destination batch a rank-one input carries the SVD's own refusal and an
/// input in the wrong direction (`m < n` for left, `n < m` for right) its
/// shape refusal even when it is empty, while the inputs around them
/// succeed.
#[test]
fn polar_refuses_without_a_destination_and_per_input() {
    let engine = &mut CpuEngine::serial();
    let good = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 7.0];
    for op in [
        DenseFactorization::LeftPolar,
        DenseFactorization::RightPolar,
    ] {
        let left = op == DenseFactorization::LeftPolar;
        let (ok, wrong, empty_wrong) = if left {
            (vec![3, 2], vec![2, 3], vec![0, 3])
        } else {
            (vec![2, 3], vec![3, 2], vec![3, 0])
        };
        let shapes = [ok.clone(), vec![4], wrong, empty_wrong, ok];
        let data: Vec<Vec<f64>> = shapes
            .iter()
            .map(|shape| good[..shape.iter().product::<usize>()].to_vec())
            .collect();
        let rank_one = DenseRead::F64(DenseView::new(&data[1], &[4], &[1], 0).unwrap());
        let rank_error = DefaultDenseExecutor::new()
            .svd(engine, rank_one)
            .unwrap_err();
        let (delivered, _) = run_batch_into(engine, op, &shapes, &data);
        let direction = |outcome: &Result<(), FactorFailure>| {
            matches!(
                outcome,
                Err(FactorFailure::Solver(DenseError::ShapeMismatch { op, .. }))
                    if *op == if left { "left_polar" } else { "right_polar" }
            )
        };
        assert_eq!(delivered.len(), 5, "{op:?}");
        assert_eq!(delivered[0], (0, Ok(())), "{op:?}");
        assert_eq!(
            delivered[1],
            (1, Err(FactorFailure::Solver(rank_error))),
            "{op:?}"
        );
        assert!(direction(&delivered[2].1), "{op:?}: {:?}", delivered[2]);
        assert!(direction(&delivered[3].1), "{op:?}: {:?}", delivered[3]);
        assert_eq!(delivered[4], (4, Ok(())), "{op:?}");

        let input = DenseRead::F64(DenseView::new(&good, &[3, 2], &[1, 3], 0).unwrap());
        {
            let executor = &mut DefaultDenseExecutor::new() as &mut dyn DenseExecutor;
            let error = factorize_all(executor, engine, op, &[input]).unwrap_err();
            assert!(
                matches!(
                    error,
                    DenseError::Unsupported {
                        op: "factorize_batch",
                        ..
                    }
                ),
                "{op:?}: {error:?}"
            );
        }
    }
}

/// Purpose: a polar destination that also asks for the eigenbasis of `P`
/// receives `vh` with orthonormal rows and descending nonnegative `s` such
/// that `P = vh^H diag(s) vh`, and its `W` and `P` are bit for bit those of
/// the same batch without the eigenbasis (one kernel, one SVD): tall,
/// square and trailing-batch inputs, both directions, real and complex.
fn polar_eigenbasis_laws<T: Elem>(tol: f64) {
    // Two lanes, so the two-item input is cut and its eigenbasis with it.
    let engine = &mut outer_engine(2);
    for op in [
        DenseFactorization::LeftPolar,
        DenseFactorization::RightPolar,
    ] {
        let left = op == DenseFactorization::LeftPolar;
        for (seed, tall) in [vec![5, 3], vec![3, 3], vec![4, 2, 2]]
            .into_iter()
            .enumerate()
        {
            let mut shape = tall;
            if !left {
                shape.swap(0, 1);
            }
            let (m, n) = (shape[0], shape[1]);
            let batch = &shape[2..];
            let items = batch.iter().product::<usize>();
            let order = if left { n } else { m };
            let data = input_data::<T>(&shape, false, seed + 1);
            let (_, plain) =
                run_batch_into(engine, op, &[shape.clone()], std::slice::from_ref(&data));

            let mut buffers = Buffers::<T>::new(
                op,
                dest_shapes(op, &shape, FactorPlacement::AsComputed),
                7.0,
            );
            let vh_shape = [&[order, order][..], batch].concat();
            let s_shape = [&[order][..], batch].concat();
            let (vh_strides, s_strides) = (strides(&vh_shape), strides(&s_shape));
            let mut vh = vec![T::make(Complex64::new(7.0, 0.0)); order * order * items];
            let mut s = vec![T::Real::make(Complex64::new(7.0, 0.0)); order * items];
            let input_strides = strides(&shape);
            {
                let input = T::read(DenseView::new(&data, &shape, &input_strides, 0).unwrap());
                let dest = buffers
                    .dest(op, FactorPlacement::AsComputed)
                    .with_eigenbasis(
                        T::write(DenseViewMut::new(&mut vh, &vh_shape, &vh_strides, 0).unwrap()),
                        T::Real::write(DenseViewMut::new(&mut s, &s_shape, &s_strides, 0).unwrap()),
                    );
                DefaultDenseExecutor::new()
                    .factorize_batch_into(
                        engine,
                        op,
                        &[input],
                        &mut [dest],
                        &mut |_, _, outcome| outcome.map_err(FactorFailure::into_error),
                    )
                    .unwrap();
            }
            let (expected, actual) = (plain[0].widened(op), buffers.widened(op));
            for (expected, actual) in expected.iter().zip(&actual) {
                let bits = |v: &Vec<Complex64>| {
                    v.iter()
                        .map(|z| (z.re.to_bits(), z.im.to_bits()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(
                    bits(expected),
                    bits(actual),
                    "{op:?} {shape:?}: W, P bitwise"
                );
            }
            let p = &actual[if left { 1 } else { 0 }];
            let vh: Vec<Complex64> = vh.iter().map(|&v| v.to_c64()).collect();
            let s: Vec<f64> = s.iter().map(|&v| v.to_c64().re).collect();
            let identity: Vec<Complex64> = (0..order * order)
                .map(|i| Complex64::new(if i % (order + 1) == 0 { 1.0 } else { 0.0 }, 0.0))
                .collect();
            for item in 0..items {
                let what = format!("{op:?} {shape:?} item {item}");
                let vh = &vh[item * order * order..][..order * order];
                let s = &s[item * order..][..order];
                assert!(
                    s.windows(2).all(|pair| pair[0] >= pair[1]) && s[order - 1] >= 0.0,
                    "{what}: s {s:?}"
                );
                let v = adjoint_items(vh, order, order);
                assert_matrix_close(
                    &matmul(vh, &v, [order, order, order]),
                    &identity,
                    tol,
                    &format!("{what}: vh vh^H"),
                );
                let scaled: Vec<Complex64> =
                    (0..order * order).map(|i| vh[i] * s[i % order]).collect();
                assert_matrix_close(
                    &matmul(&v, &scaled, [order, order, order]),
                    &p[item * order * order..][..order * order],
                    tol,
                    &format!("{what}: vh^H s vh = P"),
                );
            }
        }
    }
}

#[test]
fn polar_eigenbasis() {
    polar_eigenbasis_laws::<f64>(1.0e-12);
    polar_eigenbasis_laws::<Complex64>(1.0e-12);
}

/// Purpose: only the polar decompositions write an eigenbasis; any other
/// destination op given one is refused as `Unsupported` before any solve.
#[test]
fn eigenbasis_refused_off_polar() {
    let engine = &mut CpuEngine::serial();
    let data = [1.0_f64, 2.0, 3.0, 4.0, 5.0, 7.0];
    let op = DenseFactorization::Svd;
    let mut buffers = Buffers::<f64>::new(
        op,
        dest_shapes(op, &[3, 2], FactorPlacement::AsComputed),
        7.0,
    );
    let (mut vh, mut s) = (vec![7.0_f64; 4], vec![7.0_f64; 2]);
    let input = DenseRead::F64(DenseView::new(&data, &[3, 2], &[1, 3], 0).unwrap());
    let dest = buffers
        .dest(op, FactorPlacement::AsComputed)
        .with_eigenbasis(
            DenseWrite::F64(DenseViewMut::new(&mut vh, &[2, 2], &[1, 2], 0).unwrap()),
            DenseWrite::F64(DenseViewMut::new(&mut s, &[2], &[1], 0).unwrap()),
        );
    let error = DefaultDenseExecutor::new()
        .factorize_batch_into(engine, op, &[input], &mut [dest], &mut |_, _, _| {
            panic!("a refused batch delivers nothing")
        })
        .unwrap_err();
    assert!(matches!(error, DenseError::Unsupported { .. }), "{error:?}");
}

/// `exp` of the Hermitian `[[a, conj(b)], [b, a]]`, column-major:
/// `e^a [[cosh |b|, conj(b)/|b| sinh |b|], [b/|b| sinh |b|, cosh |b|]]`.
fn exp_two_by_two(a: f64, b: Complex64) -> Vec<Complex64> {
    let r = b.norm();
    let (cosh, sinh) = (a.exp() * r.cosh(), a.exp() * r.sinh());
    let phase = b / r;
    vec![
        Complex64::new(cosh, 0.0),
        phase * sinh,
        phase.conj() * sinh,
        Complex64::new(cosh, 0.0),
    ]
}

/// The exact Hermitian structure of each column-major `n x n` item: the
/// lower triangle the upper one's adjoint, the diagonal real.
fn assert_exactly_hermitian(data: &[Complex64], n: usize, what: &str) {
    for item in data.chunks_exact(n * n) {
        for col in 0..n {
            for row in 0..n {
                assert_eq!(
                    item[row + n * col],
                    item[col + n * row].conj(),
                    "{what}: ({row}, {col})"
                );
            }
        }
    }
}

/// Purpose: the Hermitian exponential's destinations hold the closed form
/// on the default executor, for every scalar: `[[a, conj(b)], [b, a]]` (hand formula above), a diagonal
/// `3 x 3`, a two-item trailing batch, `1 x 1`, exactly Hermitian; empty
/// extents deliver success.
fn exp_closed_form<T: Elem>(tol: f64) {
    let engine = &mut CpuEngine::serial();
    let widen = |values: &[T]| values.iter().map(|&v| v.to_c64()).collect::<Vec<_>>();
    let make = |values: &[Complex64]| values.iter().map(|&v| T::make(v)).collect::<Vec<_>>();
    let (a, b) = (0.25, Complex64::new(0.3, 0.4));
    let pair = make(&[Complex64::new(a, 0.0), b, b.conj(), Complex64::new(a, 0.0)]);
    // A real scalar keeps `b`'s real part only.
    let b = widen(&pair)[1];
    let real = |v: f64| Complex64::new(v, 0.0);
    let diagonal = |values: &[f64]| {
        let n = values.len();
        let mut out = vec![real(0.0); n * n];
        for (i, &v) in values.iter().enumerate() {
            out[i * (n + 1)] = real(v);
        }
        out
    };
    let exp_diagonal =
        |values: &[f64]| diagonal(&values.iter().map(|v| v.exp()).collect::<Vec<_>>());
    let cases: Vec<(Vec<usize>, Vec<T>, Vec<Complex64>)> = vec![
        (vec![2, 2], pair.clone(), exp_two_by_two(a, b)),
        (
            vec![3, 3],
            make(&diagonal(&[-1.0, 0.5, 2.0])),
            exp_diagonal(&[-1.0, 0.5, 2.0]),
        ),
        (
            vec![2, 2, 2],
            [pair.clone(), make(&diagonal(&[1.0, -2.0]))].concat(),
            [exp_two_by_two(a, b), exp_diagonal(&[1.0, -2.0])].concat(),
        ),
        (
            vec![1, 1],
            make(&[real(-0.75)]),
            vec![real((-0.75_f64).exp())],
        ),
        (vec![0, 0], vec![], vec![]),
        (vec![2, 2, 0], vec![], vec![]),
    ];
    let shapes: Vec<_> = cases.iter().map(|case| case.0.clone()).collect();
    let data: Vec<_> = cases.iter().map(|case| case.1.clone()).collect();
    let op = DenseFactorization::ExpViaEigh;
    {
        let (delivered, buffers) = run_batch_into(engine, op, &shapes, &data);
        assert_eq!(
            delivered,
            (0..shapes.len()).map(|i| (i, Ok(()))).collect::<Vec<_>>(),
        );
        for ((shape, _, expected), buffers) in cases.iter().zip(&buffers) {
            let what = format!("{shape:?}");
            let exp = &buffers.widened(op)[0];
            assert_matrix_close(&exp[..expected.len()], expected, tol, &what);
            if !expected.is_empty() {
                assert_exactly_hermitian(exp, shape[0], &what);
            }
        }
    }
}

#[test]
fn exp_destinations_hold_the_closed_form() {
    exp_closed_form::<f32>(1.0e-5);
    exp_closed_form::<f64>(1.0e-13);
    exp_closed_form::<Complex32>(1.0e-5);
    exp_closed_form::<Complex64>(1.0e-13);
}

/// Purpose: the Hermitian exponential is finite wherever the result is
/// representable, even where `exp` of an eigenvalue alone overflows:
/// `[[355, 355], [355, 355]]` has eigenvalues `0` and `710`, and every
/// entry of its exponential is `(e^710 ± 1) / 2 = e^(710 - ln 2)` to double
/// precision, on the default executor.
#[test]
fn exp_is_finite_where_only_the_eigenvalue_exponential_overflows() {
    let engine = &mut CpuEngine::serial();
    let op = DenseFactorization::ExpViaEigh;
    let shapes = [vec![2, 2]];
    let data = [vec![355.0_f64; 4]];
    let expected = vec![Complex64::new((710.0 - std::f64::consts::LN_2).exp(), 0.0); 4];
    let (delivered, buffers) = run_batch_into(engine, op, &shapes, &data);
    assert_eq!(delivered, vec![(0, Ok(()))]);
    assert_matrix_close(&buffers[0].widened(op)[0], &expected, 1.0e-12, "exp");
}

/// Purpose: the general exponential of every item of a batch input on lanes:
/// `[[0, x], [0, 0]]` is nilpotent, so its exponential is `[[1, x], [0, 1]]`;
/// `x = 100` takes squarings. A nonfinite entry, and finite entries whose
/// 1-norm overflows, are their own input's `Output` failure.
fn pade_closed_form<T: Elem>(tol: f64) {
    let op = DenseFactorization::ExpViaPade;
    let real = |value: f64| T::make(Complex64::new(value, 0.0));
    let (zero, one) = (real(0.0), Complex64::new(1.0, 0.0));
    let xs: Vec<f64> = (0..9).map(|item| [0.0, 0.5, 100.0][item % 3]).collect();
    let items: Vec<T> = xs
        .iter()
        .flat_map(|&x| [zero, zero, real(x), zero])
        .collect();
    let want: Vec<Complex64> = xs
        .iter()
        .flat_map(|&x| [one, zero.to_c64(), Complex64::new(x, 0.0), one])
        .collect();
    let max = if std::mem::size_of::<T::Real>() == 4 {
        f64::from(f32::MAX)
    } else {
        f64::MAX
    };
    let (delivered, buffers) = run_batch_into(
        &mut outer_engine(4),
        op,
        &[vec![2, 2, 9], vec![2, 2], vec![2, 2]],
        &[
            items,
            vec![real(1.0), real(0.5), real(f64::NAN), real(2.0)],
            vec![real(max); 4],
        ],
    );
    assert_matrix_close(&buffers[0].widened(op)[0], &want, tol, "exp");
    assert_eq!(delivered[0], (0, Ok(())));
    for (outcome, check) in delivered[1..]
        .iter()
        .zip([crate::EXP_ENTRY_CHECK, crate::EXP_NORM_CHECK])
    {
        assert!(
            matches!(
                &outcome.1,
                Err(FactorFailure::Output(DenseError::NumericalFailure { op, .. })) if *op == check
            ),
            "{outcome:?}"
        );
    }
}

#[test]
fn pade_destinations_hold_the_closed_form() {
    pade_closed_form::<f64>(1.0e-13);
    pade_closed_form::<Complex64>(1.0e-13);
}

/// Purpose: the products of a `c64` job above `2^17` multiply-adds
/// (`64^3 = 2^18`) run faer on a serial engine and tcontract's packed driver
/// on a wider one.
#[test]
fn a_serial_engine_plans_no_packed_product() {
    let shape = vec![64, 64];
    let data = [vec![Complex64::new(0.0, 0.0); 64 * 64]];
    for op in [
        DenseFactorization::ExpViaPade,
        DenseFactorization::ExpViaEigh,
        DenseFactorization::LeftPolar,
    ] {
        for (mut engine, packed) in [(CpuEngine::serial(), false), (outer_engine(2), true)] {
            let recording = crate::probe::record();
            let (delivered, _) =
                run_batch_into(&mut engine, op, std::slice::from_ref(&shape), &data);
            assert_eq!(delivered, [(0, Ok(()))], "{op:?}");
            let plans = recording.get(crate::probe::Event::FactorPlanPacked);
            assert_eq!(plans > 0, packed, "{op:?}");
        }
    }
}

/// Purpose: the Hermitian exponential has only a destination form, and each
/// input's refusal is its own `Solver` outcome: the owned batch refuses it with `Unsupported` before any solve; in a destination
/// batch a rank-one input carries the eigensolver's own refusal and a
/// non-square input its squareness refusal even when it is empty, while the
/// inputs around them succeed; an empty batch delivers nothing.
#[test]
fn exp_refuses_without_a_destination_and_per_input() {
    let engine = &mut CpuEngine::serial();
    let op = DenseFactorization::ExpViaEigh;
    let good = [1.0_f64, 2.0, 2.0, 4.0, 5.0, 7.0];
    let shapes = [vec![2, 2], vec![4], vec![2, 3], vec![0, 3], vec![2, 2]];
    let data: Vec<Vec<f64>> = shapes
        .iter()
        .map(|shape| good[..shape.iter().product::<usize>()].to_vec())
        .collect();
    let refusal = |engine: &mut dyn Engine, shape: &[usize], data: &[f64]| {
        let layout = strides(shape);
        let input = DenseRead::F64(DenseView::new(data, shape, &layout, 0).unwrap());
        DefaultDenseExecutor::new().eigh(engine, input).unwrap_err()
    };
    let expected: Vec<_> = (0..shapes.len())
        .map(|i| {
            if shapes[i] == [2, 2] {
                (i, Ok(()))
            } else {
                (
                    i,
                    Err(FactorFailure::Solver(refusal(engine, &shapes[i], &data[i]))),
                )
            }
        })
        .collect();
    {
        let executor = &mut DefaultDenseExecutor::new() as &mut dyn DenseExecutor;
        let (delivered, _) = run_batch_into_on(executor, engine, op, &shapes, &data);
        assert_eq!(delivered, expected);
        let (delivered, _) = run_batch_into_on(executor, engine, op, &[], &[] as &[Vec<f64>]);
        assert!(delivered.is_empty());
    }

    let input = DenseRead::F64(DenseView::new(&good[..4], &[2, 2], &[1, 2], 0).unwrap());
    {
        let executor = &mut DefaultDenseExecutor::new() as &mut dyn DenseExecutor;
        let error = factorize_all(executor, engine, op, &[input]).unwrap_err();
        assert!(
            matches!(
                error,
                DenseError::Unsupported {
                    op: "factorize_batch",
                    ..
                }
            ),
            "{error:?}"
        );
    }
}

/// The eigenvalue check's failure: symtn's own `NumericalFailure`.
fn eigenvalue_check_failure() -> FactorFailure {
    FactorFailure::Output(DenseError::NumericalFailure {
        backend: crate::DenseBackend::Tenferro,
        op: crate::EIGH_EIGENVALUE_CHECK,
        message: "eigenvalues must be finite".to_string(),
    })
}

/// Purpose: on the native provider a finite Hermitian input whose largest
/// eigenvalue overflows (`[[M, M], [M, M]]`, `M = f64::MAX / sqrt(2)`, so
/// `2 M = inf`) is that input's `Output` failure from symtn's eigenvalue
/// check, not a provider error, and the input after it still succeeds.
#[test]
fn native_exp_tags_an_overflowing_eigenvalue_as_an_output_failure() {
    let engine = &mut CpuEngine::serial();
    let m = f64::MAX / std::f64::consts::SQRT_2;
    let (delivered, _) = run_batch_into(
        engine,
        DenseFactorization::ExpViaEigh,
        &[vec![2, 2], vec![2, 2]],
        &[vec![m; 4], vec![1.0, 0.5, 0.5, 2.0]],
    );
    assert_eq!(
        delivered,
        vec![(0, Err(eigenvalue_check_failure())), (1, Ok(()))]
    );
}

/// Purpose: on a pooled engine a batch input's factors are those of its
/// items, whatever the item count against the four lanes: fewer items, one
/// more than two per lane, and an input of two batch axes. Per item
/// `Q R = A` (QR) and `A V = V diag(w)` with ascending `w` (eigh); the bits
/// are a serial engine's, since every forced lane has one slot.
#[test]
fn cut_batch_inputs_hold_every_item() {
    let shapes = [
        vec![3, 3, 3],
        vec![3, 3, 9],
        vec![3, 3, 2, 5],
        vec![3, 3, 5, 1],
    ];
    for op in [DenseFactorization::Qr, DenseFactorization::Eigh] {
        let data: Vec<Vec<Complex64>> = shapes
            .iter()
            .enumerate()
            .map(|(seed, shape)| input_data(shape, op == DenseFactorization::Eigh, seed))
            .collect();
        for (index, (shape, data)) in shapes.iter().zip(&data).enumerate() {
            // Alone in its call, and with the other inputs.
            let alone = run_batch_into(
                &mut outer_engine(4),
                op,
                std::slice::from_ref(shape),
                std::slice::from_ref(data),
            );
            assert_eq!(alone.0, [(0, Ok(()))]);
            let outputs = alone.1[0].widened(op);
            for (item, a) in data.as_chunks::<9>().0.iter().enumerate() {
                let what = format!("{op:?} input {index} item {item}");
                let of = |output: usize| &outputs[output][item * 9..][..9];
                let (left, right) = if op == DenseFactorization::Qr {
                    (matmul(of(0), of(1), [3, 3, 3]), a.to_vec())
                } else {
                    let w = &outputs[0][item * 3..][..3];
                    assert!(w.windows(2).all(|pair| pair[0].re <= pair[1].re), "{what}");
                    let scaled: Vec<_> = (0..9).map(|i| of(1)[i] * w[i / 3]).collect();
                    (matmul(a, of(1), [3, 3, 3]), scaled)
                };
                assert_matrix_close(&left, &right, 1.0e-12, &what);
            }
        }
        let [cut, whole] = [&mut outer_engine(4), &mut CpuEngine::serial()]
            .map(|engine| run_batch_into(engine, op, &shapes, &data));
        assert_eq!(cut.0, whole.0);
        for (cut, whole) in cut.1.iter().zip(&whole.1) {
            assert_eq!(cut.widened(op), whole.widened(op), "{op:?}");
        }
    }
}

/// Purpose: which batch inputs the driver cuts, and that the pieces reach the
/// lanes. Per batch: its inputs' (order, items), the blocks solved per
/// input and the lanes, by hand from the rule on four lanes:
/// - an input alone is one lane whole and four cut;
/// - `40, 40, 40, 8` items load four lanes with up to 40, cut with 32;
/// - eight equal inputs balance whole; seven are two lanes' 18 against a mean
///   of 15.75, less than the one item per input a cut may leave;
/// - four single matrices of eight times the item cost beside 30 items load a
///   lane with 30 whole against a mean of 15.5.
///
/// Under Auto with fan-out from five items only, nine items would get four
/// lanes but their four pieces one, so the input stays whole.
#[test]
fn unbalanced_batch_inputs_are_cut() {
    use crate::block_kernel::factor::owners;
    let check = |mut engine: CpuEngine, inputs: &[(usize, usize)], blocks: &[usize], lanes| {
        let shapes: Vec<_> = inputs.iter().map(|&(n, items)| vec![n, n, items]).collect();
        let data: Vec<Vec<f64>> = (shapes.iter().enumerate())
            .map(|(seed, shape)| input_data(shape, true, seed))
            .collect();
        let mark = owners::mark();
        let recording = crate::probe::record();
        run_batch_into(&mut engine, DenseFactorization::Eigh, &shapes, &data);
        let ran = recording.get(crate::probe::Event::BlockLanes);
        assert_eq!(ran, lanes, "{inputs:?}");
        let solved: Vec<_> = (data.iter().map(|data| data.as_ptr_range()))
            .map(|range| owners::within(mark, range.start as usize..range.end as usize).len())
            .collect();
        assert_eq!(solved, blocks, "{inputs:?}");
    };
    let outer = || outer_engine(4);
    check(outer(), &[(3, 9)], &[4], 4);
    check(outer(), &[(3, 40), (3, 40), (3, 40), (3, 8)], &[4; 4], 4);
    check(outer(), &[(3, 9); 8], &[1; 8], 4);
    check(outer(), &[(3, 9); 7], &[1; 7], 4);
    let single = (16, 1);
    let mixed = [single, single, single, single, (8, 30)];
    check(outer(), &mixed, &[1, 1, 1, 1, 4], 4);
    let model = tcontract_exec::WorkModel::default()
        .with_muladds_per_ns(1.0e-6)
        .with_min_items(5);
    let few = tcontract_exec::BatchPolicy::default().with_model(model);
    let auto = super::block_svd::engine(4, few);
    check(auto, &[(3, 9)], &[1], 1);
}
