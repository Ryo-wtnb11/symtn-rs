//! The [`FactorGauge`] of a solved destination, applied to its placed
//! outputs: on a native lane right after the block's solve, split over the
//! lane's team, and on every other route serially before delivery. Both run
//! the same two sweeps.
//!
//! The gauge scales a column-scaled factor `C` (`Q`, `L` or `U`) by columns
//! and a row-scaled factor `Rw` (`R`, the LQ `Q` or `Vh`) by rows, one phase
//! per index `j`. Each phase depends only on entries of index `j` as solved
//! (a diagonal entry, `U` column `j` or `Rw` row `j`), never on another
//! index's scaling, so the first sweep splits the indices over the team:
//! it finds each phase, scales `C`'s column `j` and records `Rw`'s row
//! multiplier; the second splits `Rw`'s columns and applies the multipliers.
//! Every element is multiplied by the same phase as a serial loop would, so
//! the result does not depend on the split.
//!
//! Why the multipliers are kept in a buffer rather than found again in the
//! second sweep: the phase of row `j` is read from entries the sweep
//! rescales (a diagonal entry, or row `j` of `Rw`), held by another worker.
//!
//! The structural zeros of a triangular factor (below `R`'s diagonal, above
//! `L`'s) are not touched.

use std::ops::Range;

use num_complex::{Complex32, Complex64};

use crate::factor_dest::{Element, FactorDest, FactorGauge};
use crate::{DenseFactorization, DenseWrite, FactorPlacement};

/// A scalar the gauges scale: the phases are computed in `Complex64`, as
/// MatrixAlgebraKit's `sign_safe` / `sign` of the widened entry, and
/// narrowed back.
pub(crate) trait GaugeScalar:
    Element + core::ops::Mul<Output = Self> + PartialEq + Send + Sync
{
    /// The multiplier of a row that keeps its phase (zero: a phase has
    /// modulus one, so no phase equals it).
    const NO_PHASE: Self;
    /// Real multiplies per scaled entry, the gauges' work unit.
    #[cfg_attr(not(feature = "cpu-faer"), allow(dead_code))]
    const MULTIPLIES: f64;
    fn widen(self) -> Complex64;
    fn narrow(value: Complex64) -> Self;
}

impl GaugeScalar for f32 {
    const NO_PHASE: Self = 0.0;
    const MULTIPLIES: f64 = 1.0;
    fn widen(self) -> Complex64 {
        Complex64::new(self as f64, 0.0)
    }
    fn narrow(value: Complex64) -> Self {
        value.re as f32
    }
}

impl GaugeScalar for f64 {
    const NO_PHASE: Self = 0.0;
    const MULTIPLIES: f64 = 1.0;
    fn widen(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }
    fn narrow(value: Complex64) -> Self {
        value.re
    }
}

impl GaugeScalar for Complex32 {
    const NO_PHASE: Self = Complex32::new(0.0, 0.0);
    const MULTIPLIES: f64 = 4.0;
    fn widen(self) -> Complex64 {
        Complex64::new(self.re as f64, self.im as f64)
    }
    fn narrow(value: Complex64) -> Self {
        Complex32::new(value.re as f32, value.im as f32)
    }
}

impl GaugeScalar for Complex64 {
    const NO_PHASE: Self = Complex64::new(0.0, 0.0);
    const MULTIPLIES: f64 = 4.0;
    fn widen(self) -> Complex64 {
        self
    }
    fn narrow(value: Complex64) -> Self {
        value
    }
}

/// One gauge on its placed outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// `[q, r]`: phases of `R`'s diagonal.
    Qr,
    /// `[l, q]`: phases of `L`'s diagonal.
    Lq,
    /// Compact `[u, s, vh]`: phases of `U`'s columns.
    SvdLeft,
    /// Compact `[u, s, vh]`: phases of `Vh`'s rows.
    SvdRight,
    /// Full `[u, s, vh]`: `U`'s columns, then `Vh`'s unpaired rows.
    SvdFull,
}

impl Kind {
    /// The output index of the row-scaled factor; the column-scaled factor
    /// is output 0.
    fn row_factor(self) -> usize {
        match self {
            Kind::Qr | Kind::Lq => 1,
            Kind::SvdLeft | Kind::SvdRight | Kind::SvdFull => 2,
        }
    }
}

/// The gauge `gauge` of `op`'s outputs under `placement`, `None` for
/// [`FactorGauge::AsSolved`] and for an op the gauge does not apply to.
/// A QR placed as the adjoint problem is an LQ.
pub(crate) fn kind(
    op: DenseFactorization,
    placement: FactorPlacement,
    gauge: FactorGauge,
) -> Option<Kind> {
    use DenseFactorization as Op;
    let adjoint = placement == FactorPlacement::Adjoint;
    match (gauge, op) {
        (FactorGauge::PositiveDiagonal, Op::Qr) if adjoint => Some(Kind::Lq),
        (FactorGauge::PositiveDiagonal, Op::Qr | Op::QrFull) if !adjoint => Some(Kind::Qr),
        (FactorGauge::PositiveDiagonal, Op::Lq) if !adjoint => Some(Kind::Lq),
        (FactorGauge::LargestInLeft, Op::Svd) => Some(Kind::SvdLeft),
        (FactorGauge::LargestInLeft, Op::SvdFull) => Some(Kind::SvdFull),
        (FactorGauge::LargestInRight, Op::Svd) => Some(Kind::SvdRight),
        _ => None,
    }
}

/// The row multipliers one gauged input of `m x n` needs: at most the
/// row-scaled factor's rows.
#[cfg_attr(not(feature = "cpu-faer"), allow(dead_code))]
pub(crate) fn multipliers_len(m: usize, n: usize) -> usize {
    m.max(n)
}

/// Where a gauge's sweeps run.
pub(crate) enum Sweep<'s, 'e> {
    /// On the calling thread.
    Serial,
    /// Split over the team of a lane's item token, borrowed from the lane.
    #[cfg(feature = "cpu-faer")]
    Team(&'s mut tcontract_exec::Exec<'e>),
    #[cfg(not(feature = "cpu-faer"))]
    #[allow(dead_code)]
    Unused(std::marker::PhantomData<(&'s (), &'e ())>),
}

impl Sweep<'_, '_> {
    /// The workers a sweep over `entries` scaled entries of `T` takes: the
    /// token's width rule over that work in the engine's work model.
    fn width<T: GaugeScalar>(&self, entries: usize) -> usize {
        match self {
            #[cfg(feature = "cpu-faer")]
            Sweep::Team(exec) => {
                let work = entries as f64 * T::MULTIPLIES;
                let model = &exec.batch_policy().model;
                exec.width_for(crate::block_kernel::driver::work_model_ns(model, work), 1)
            }
            _ => {
                let _ = entries;
                1
            }
        }
    }

    /// `f(range, part)` over disjoint ranges covering `indices`, at most
    /// `width` of them, `part` cut to each range by `split(part, len)`
    /// (the first `len` indices, then the rest).
    fn split<S: Default + Send>(
        &mut self,
        width: usize,
        indices: Range<usize>,
        part: S,
        split: &(impl Fn(S, usize) -> (S, S) + Sync),
        f: &(impl Fn(Range<usize>, S) + Sync),
    ) {
        match self {
            #[cfg(feature = "cpu-faer")]
            Sweep::Team(exec) => split_on(exec.token(), width, indices, part, split, f),
            _ => {
                let _ = (width, split);
                f(indices, part)
            }
        }
    }
}

/// [`Sweep::split`] on a team token: the range is halved, each half on a
/// share of the width proportional to its length, recursively, so every
/// worker gets one contiguous range and no slot list is allocated.
#[cfg(feature = "cpu-faer")]
fn split_on<S: Default + Send>(
    token: tenferro_cpu::threadteam::Exec<'_>,
    width: usize,
    indices: Range<usize>,
    part: S,
    split: &(impl Fn(S, usize) -> (S, S) + Sync),
    f: &(impl Fn(Range<usize>, S) + Sync),
) {
    let width = width.min(indices.len()).min(token.budget().get());
    if width <= 1 {
        return f(indices, part);
    }
    let shares = [width / 2, width - width / 2];
    let mid = indices.start + indices.len() * shares[0] / width;
    let (first, rest) = split(part, mid - indices.start);
    let mut slots = [(indices.start..mid, first), (mid..indices.end, rest)];
    // Shares sum to `width`, at most the token's budget, so the fork runs.
    let forked = token.fork_sized_slots(&shares, &mut slots, |i, (range, part), child| {
        split_on(
            child,
            shares[i],
            range.clone(),
            std::mem::take(part),
            split,
            f,
        )
    });
    if forked.is_err() {
        for (range, part) in slots {
            f(range, part);
        }
    }
}

/// [`gauge_into`] of a destination the serial routes deliver; its
/// multipliers are this call's own buffer.
pub(crate) fn gauge_serial(op: DenseFactorization, dest: &mut FactorDest<'_>) {
    let Some(kind) = kind(op, dest.placement(), dest.gauge()) else {
        return;
    };
    fn typed<T: GaugeScalar>(kind: Kind, outputs: &mut [Option<DenseWrite<'_>>; 3]) {
        let rows = |output: &Option<DenseWrite<'_>>| output.as_ref().map_or(0, |o| o.shape()[0]);
        let len = rows(&outputs[kind.row_factor()]);
        let mut multipliers = vec![T::NO_PHASE; len];
        gauge_into::<T>(kind, outputs, &mut multipliers, &mut Sweep::Serial);
    }
    match dest.outputs[0] {
        Some(DenseWrite::F32(_)) => typed::<f32>(kind, &mut dest.outputs),
        Some(DenseWrite::F64(_)) => typed::<f64>(kind, &mut dest.outputs),
        Some(DenseWrite::C32(_)) => typed::<Complex32>(kind, &mut dest.outputs),
        Some(DenseWrite::C64(_)) => typed::<Complex64>(kind, &mut dest.outputs),
        _ => {}
    }
}

/// Brings the validated compact column-major `outputs` (`[rows, cols,
/// batch..]` each) of one input to `kind`, item by item; `multipliers` holds
/// at least the row-scaled factor's rows.
pub(crate) fn gauge_into<T: GaugeScalar>(
    kind: Kind,
    outputs: &mut [Option<DenseWrite<'_>>; 3],
    multipliers: &mut [T],
    sweep: &mut Sweep<'_, '_>,
) {
    let [first, second, third] = outputs;
    let row_factor = if kind.row_factor() == 1 {
        second
    } else {
        third
    };
    let (Some(c), Some(r)) = (first.as_mut(), row_factor.as_mut()) else {
        return;
    };
    let ([c_rows, c_cols], [r_rows, r_cols]) = (head(c.shape()), head(r.shape()));
    let (Some(c), Some(r)) = (T::compact(c), T::compact(r)) else {
        debug_assert!(false, "validation checked the outputs' dtype");
        return;
    };
    let (c_item, r_item) = (c_rows * c_cols, r_rows * r_cols);
    if c_item == 0 || r_item == 0 {
        return;
    }
    let multipliers = &mut multipliers[..r_rows];
    let width = sweep.width::<T>(c_item + r_item);
    for (c, r) in c.chunks_exact_mut(c_item).zip(r.chunks_exact_mut(r_item)) {
        let item = Item {
            c_rows,
            c_cols,
            r_rows,
            r_cols,
        };
        gauge_item(kind, item, c, r, multipliers, sweep, width);
    }
}

fn head(shape: &[usize]) -> [usize; 2] {
    [shape[0], shape[1]]
}

/// The extents of one item's column-scaled factor `c` and row-scaled
/// factor `r`.
#[derive(Clone, Copy)]
pub(crate) struct Item {
    pub(crate) c_rows: usize,
    pub(crate) c_cols: usize,
    pub(crate) r_rows: usize,
    pub(crate) r_cols: usize,
}

/// One item's two sweeps, each split into at most `width` ranges.
pub(crate) fn gauge_item<T: GaugeScalar>(
    kind: Kind,
    item: Item,
    c: &mut [T],
    r: &mut [T],
    multipliers: &mut [T],
    sweep: &mut Sweep<'_, '_>,
    width: usize,
) {
    let Item {
        c_rows,
        c_cols,
        r_rows,
        r_cols,
    } = item;
    // The gauged indices, and the columns of `c` the first sweep scales.
    let (gauged, c_used) = match kind {
        Kind::Qr => (r_rows.min(r_cols), r_rows.min(r_cols)),
        Kind::Lq => (c_rows.min(c_cols), c_rows.min(c_cols)),
        Kind::SvdLeft | Kind::SvdRight => (c_cols, c_cols),
        Kind::SvdFull => (c_cols.max(r_rows), c_cols),
    };
    let c = &mut c[..c_rows * c_used];
    {
        let r = &*r;
        let phases = Phases {
            kind,
            gauged,
            c_rows,
            c_used,
            paired: c_cols.min(r_rows),
            r,
            r_rows,
            r_cols,
        };
        sweep.split(
            width,
            0..c_used.max(r_rows),
            (c, &mut *multipliers),
            &|(c, m): (&mut [T], &mut [T]), at| {
                let (c_first, c_rest) = c.split_at_mut((at * c_rows).min(c.len()));
                let (m_first, m_rest) = m.split_at_mut(at.min(m.len()));
                ((c_first, m_first), (c_rest, m_rest))
            },
            &|indices, (c, m)| phases.sweep(indices, c, m),
        );
    }
    let multipliers = &*multipliers;
    // `R` is upper trapezoidal: column `col` has no entry below row `col`.
    let upper = kind == Kind::Qr;
    sweep.split(
        width,
        0..r_cols,
        r,
        &|r: &mut [T], at| r.split_at_mut((at * r_rows).min(r.len())),
        &|cols: Range<usize>, r: &mut [T]| {
            for (col, column) in cols.zip(r.chunks_exact_mut(r_rows)) {
                let end = if upper { (col + 1).min(r_rows) } else { r_rows };
                for (value, &multiplier) in column[..end].iter_mut().zip(multipliers) {
                    if multiplier != T::NO_PHASE {
                        *value = *value * multiplier;
                    }
                }
            }
        },
    );
}

/// The first sweep of one item: the read-only row-scaled factor and the
/// extents it needs.
struct Phases<'r, T> {
    kind: Kind,
    gauged: usize,
    c_rows: usize,
    /// The columns of `C` the sweep scales.
    c_used: usize,
    /// `min(c_cols, r_rows)`: the indices with both a `U` column and a `Vh`
    /// row (full SVD).
    paired: usize,
    r: &'r [T],
    r_rows: usize,
    r_cols: usize,
}

impl<T: GaugeScalar> Phases<'_, T> {
    /// Indices `indices` of the first sweep: `c` holds `C`'s columns and `m`
    /// the multipliers of `Rw`'s rows from `indices.start` on (either may
    /// end earlier).
    fn sweep(&self, indices: Range<usize>, c: &mut [T], m: &mut [T]) {
        let start = indices.start;
        let rows = self.c_rows;
        m.fill(T::NO_PHASE);
        fn column<T>(c: &mut [T], rows: usize, j: usize) -> &mut [T] {
            &mut c[j * rows..][..rows]
        }
        match self.kind {
            Kind::Qr => {
                for j in start..indices.end.min(self.gauged) {
                    if let Some(phase) = diagonal_phase(self.r[j + self.r_rows * j]) {
                        scale(column(c, rows, j - start), phase);
                        m[j - start] = phase.conj();
                    }
                }
            }
            Kind::Lq => {
                for j in start..indices.end.min(self.gauged) {
                    let col = column(c, rows, j - start);
                    if let Some(phase) = diagonal_phase(col[j]) {
                        scale(&mut col[j..], phase.conj());
                        m[j - start] = phase;
                    }
                }
            }
            Kind::SvdLeft => {
                for j in start..indices.end.min(self.gauged) {
                    if let Some(phase) = gauge_left_column(column(c, rows, j - start)) {
                        m[j - start] = phase;
                    }
                }
            }
            Kind::SvdRight => {
                let own = start..indices.end.min(self.gauged);
                self.row_phases(own, |j, phase| {
                    scale(column(c, rows, j - start), phase);
                    m[j - start] = phase.conj();
                });
            }
            Kind::SvdFull => {
                for j in start..indices.end.min(self.c_used) {
                    let phase = gauge_left_column(column(c, rows, j - start));
                    if let (Some(phase), true) = (phase, j < self.paired) {
                        m[j - start] = phase;
                    }
                }
                let own = start.max(self.paired)..indices.end.min(self.r_rows);
                self.row_phases(own, |j, phase| m[j - start] = phase.conj());
            }
        }
    }

    /// `each(j, phase)` for every row `j` of `rows` of the row-scaled factor
    /// whose first largest-magnitude entry is not real non-negative, found
    /// in one sweep over the columns per tile of rows.
    fn row_phases(&self, rows: Range<usize>, mut each: impl FnMut(usize, T)) {
        for start in rows.clone().step_by(ROW_TILE) {
            let tile = start..rows.end.min(start + ROW_TILE);
            let mut best = [(Complex64::new(0.0, 0.0), 0.0); ROW_TILE];
            for col in 0..self.r_cols {
                let column = &self.r[tile.start + self.r_rows * col..][..tile.len()];
                for (value, (best, best_norm_sqr)) in column.iter().zip(&mut best) {
                    let value = value.widen();
                    let norm_sqr = value.norm_sqr();
                    if *best_norm_sqr < norm_sqr {
                        *best = value;
                        *best_norm_sqr = norm_sqr;
                    }
                }
            }
            for (j, (value, norm_sqr)) in tile.zip(best) {
                if let Some(phase) = unit_phase(value, norm_sqr) {
                    each(j, phase);
                }
            }
        }
    }
}

/// Rows whose largest entries one column sweep finds together. Why tile:
/// a row of a column-major factor is strided by its leading dimension, while
/// a tile of rows is read contiguously in each column; the tile's running
/// maxima live on the stack. The value bounds that array only; results do
/// not depend on it.
const ROW_TILE: usize = 64;

fn scale<T: GaugeScalar>(values: &mut [T], phase: T) {
    for value in values {
        *value = *value * phase;
    }
}

/// `phase(z)` of a diagonal entry, `None` for zero, which keeps phase one
/// (MatrixAlgebraKit `sign_safe`).
fn diagonal_phase<T: GaugeScalar>(entry: T) -> Option<T> {
    let z = entry.widen();
    let norm = z.norm();
    (norm != 0.0).then(|| T::narrow(z / norm))
}

/// The phase of a largest entry `value` of squared modulus `norm_sqr`, or
/// `None` when it already is real non-negative (or zero).
fn unit_phase<T: GaugeScalar>(value: Complex64, norm_sqr: f64) -> Option<T> {
    if norm_sqr == 0.0 || (value.im == 0.0 && value.re >= 0.0) {
        None
    } else {
        Some(T::narrow(value / norm_sqr.sqrt()))
    }
}

/// Makes the first largest-magnitude entry of `column` real non-negative
/// (`column -> column conj(phase)`) and returns `phase`, or `None` when it
/// already is.
fn gauge_left_column<T: GaugeScalar>(column: &mut [T]) -> Option<T> {
    let mut best = Complex64::new(0.0, 0.0);
    let mut best_norm_sqr = 0.0;
    for value in column.iter() {
        let value = value.widen();
        let norm_sqr = value.norm_sqr();
        if best_norm_sqr < norm_sqr {
            best = value;
            best_norm_sqr = norm_sqr;
        }
    }
    let phase = unit_phase::<T>(best, best_norm_sqr)?;
    scale(column, phase.conj());
    Some(phase)
}
