//! The matrix exponential of one square block by scaling and squaring with
//! the [13/13] Padé approximant: N. J. Higham, "The Scaling and Squaring
//! Method for the Matrix Exponential Revisited", SIAM J. Matrix Anal. Appl.
//! 26(4), 2005. It is what TensorKit's `exp!` gets per block from Julia's
//! `LinearAlgebra.exp!`.

use super::*;
use crate::factor_dest::{EXP_ENTRY_CHECK, EXP_NORM_CHECK};

/// The products of one exponential, not counting its squarings.
pub(super) const PRODUCTS: f64 = 6.0;

/// The scratch elements of [`exp_in_place`]: six matrices and the balancing
/// vector.
pub(super) fn scratch_len(order: usize) -> usize {
    (6 * order + 1) * order
}

/// The dense work of one exponential, on column-major `order x order` blocks.
pub(super) enum Step<'a, T> {
    /// `d = a b`.
    Product(&'a [T], &'a [T], &'a mut [T]),
    /// `a x = x`, solved in place.
    Solve(&'a [T], &'a mut [T]),
}

fn real<T: Scalar>(value: f64) -> T {
    T::narrow(Complex64::new(value, 0.0))
}

/// The refusal of an input no exponential is computed for.
fn refused(op: &'static str, message: &str) -> DenseError {
    DenseError::NumericalFailure {
        backend: crate::DenseBackend::Tenferro,
        op,
        message: message.to_string(),
    }
}

/// Higham's `theta_13`: the largest `||A||_1` for which the [13/13] Padé
/// approximant of `exp(A)` has backward error below the double-precision unit
/// roundoff (Higham 2005, Table 2.3). Julia's `LinearAlgebra.exp!` rounds this
/// to `5.4`; the exact constant is used here because nothing downstream depends
/// on matching Julia's choice of squaring count, only on the accuracy it buys.
const PADE13_THETA: f64 = 5.371_920_351_148_152;

/// Padé [13/13] numerator/denominator coefficients `b_0 .. b_13`, the same
/// table Julia's `LinearAlgebra.exp!` carries. `exp(A) ≈ (V - U)^-1 (V + U)`
/// with `U = A (b13 A^6 + ... )` odd and `V` even in `A`.
pub const PADE13_B: [f64; 14] = [
    64_764_752_532_480_000.0,
    32_382_376_266_240_000.0,
    7_771_770_303_897_600.0,
    1_187_353_796_428_800.0,
    129_060_195_264_000.0,
    10_559_470_521_600.0,
    670_442_572_800.0,
    33_522_128_640.0,
    1_323_241_920.0,
    40_840_800.0,
    960_960.0,
    16_380.0,
    182.0,
    1.0,
];

/// Replaces the column-major `order x order` block `matrix` by its
/// exponential, in `scratch` of [`scratch_len`] elements; `run` executes each
/// product and the one solve.
///
/// The block is balanced first (LAPACK `gebal('B')`, run where Julia's
/// `exp!` runs it and undone where Julia undoes it, see
/// [`balance_in_place`]). Then, with
/// `s = max(0, ceil(log2(||A||_1 / theta_13)))` over the *balanced* norm and
/// `B = A / 2^s`:
///
/// ```text
/// U = B (B^6 (b13 B^6 + b11 B^4 + b9 B^2) + b7 B^6 + b5 B^4 + b3 B^2 + b1 I)
/// V =    B^6 (b12 B^6 + b10 B^4 + b8 B^2) + b6 B^6 + b4 B^4 + b2 B^2 + b0 I
/// exp(B) = (V - U)^-1 (V + U),   exp(A) = exp(B)^(2^s)
/// ```
///
/// Why a single [13/13] degree while Julia switches to degree 3/5/7/9 below
/// `||A||_1 = 2.1`: the low-degree branch is a speed optimization at equal
/// accuracy, and one branch is one thing to get wrong. Values therefore agree
/// with Julia to approximant error, not bit for bit.
///
/// Six products, one solve and `s` squarings, `O(order^3)`, with no
/// allocation.
///
/// # Errors
///
/// [`EXP_ENTRY_CHECK`] for a nonfinite entry, which would otherwise come back
/// as an opaque backend failure or a silently wrong block, and
/// [`EXP_NORM_CHECK`] for finite entries whose balanced column 1-norm
/// overflows, which leaves no representable scaling count; then the errors
/// of `run`.
pub(super) fn exp_in_place<T: Scalar>(
    matrix: &mut [T],
    order: usize,
    scratch: &mut [T],
    mut run: impl FnMut(Step<'_, T>) -> Result<(), JobError>,
) -> Result<(), JobError> {
    let elements = order * order;
    let (scaled, rest) = scratch.split_at_mut(elements);
    let (power2, rest) = rest.split_at_mut(elements);
    let (power4, rest) = rest.split_at_mut(elements);
    let (power6, rest) = rest.split_at_mut(elements);
    let (inner, rest) = rest.split_at_mut(elements);
    let (even, rest) = rest.split_at_mut(elements);
    let balance = &mut rest[..order];

    scaled.copy_from_slice(matrix);
    let (window, squarings) = scale_in_place(scaled, order, balance).map_err(JobError::Output)?;

    run(Step::Product(scaled, scaled, power2))?;
    run(Step::Product(power2, power2, power4))?;
    run(Step::Product(power2, power4, power6))?;

    let b = &PADE13_B;
    // `U`, in `matrix`.
    combine(inner, &[(b[13], power6), (b[11], power4), (b[9], power2)]);
    run(Step::Product(power6, inner, even))?;
    add_terms(even, &[(b[7], power6), (b[5], power4), (b[3], power2)]);
    add_diagonal(even, order, b[1]);
    run(Step::Product(scaled, even, matrix))?;
    // `V`, in `even`.
    combine(inner, &[(b[12], power6), (b[10], power4), (b[8], power2)]);
    run(Step::Product(power6, inner, even))?;
    add_terms(even, &[(b[6], power6), (b[4], power4), (b[2], power2)]);
    add_diagonal(even, order, b[0]);

    // `(V - U) X = V + U`, solved in place in `matrix`.
    let minus_one = real::<T>(-1.0);
    for (odd, even) in matrix.iter_mut().zip(even.iter_mut()) {
        let (sum, difference) = (*even + *odd, *even + minus_one * *odd);
        (*odd, *even) = (sum, difference);
    }
    run(Step::Solve(even, matrix))?;

    let (mut image, mut square) = (&mut *matrix, &mut *power2);
    for _ in 0..squarings {
        run(Step::Product(image, image, square))?;
        std::mem::swap(&mut image, &mut square);
    }
    if squarings % 2 == 1 {
        square.copy_from_slice(image);
    }
    unbalance_rows(matrix, order, balance, window);
    unbalance_columns(matrix, order, balance, window);
    Ok(())
}

/// Balances `matrix` and scales it by `2^-s` for the squaring count `s` of
/// [`exp_in_place`]; returns the active window of [`balance_in_place`] and
/// `s`.
///
/// # Errors
///
/// The refusals of [`exp_in_place`].
fn scale_in_place<T: Scalar>(
    matrix: &mut [T],
    order: usize,
    balance: &mut [T],
) -> Result<((usize, usize), u32), DenseError> {
    if !matrix.iter().all(|value| {
        let value = value.widen();
        value.re.is_finite() && value.im.is_finite()
    }) {
        return Err(refused(EXP_ENTRY_CHECK, "entries must be finite"));
    }
    // Balanced before the norm is taken, so that a block that is merely badly
    // scaled, `[0 1e16; 1e-16 0]`, costs no squarings instead of fifty-one,
    // and does not lose the digits fifty-one squarings cost.
    let window = balance_in_place(matrix, order, balance);
    let norm1 = matrix.chunks_exact(order).fold(0.0_f64, |norm, column| {
        norm.max(column.iter().map(|value| value.widen().norm()).sum())
    });
    // The squaring count is a saturating cast: an infinite norm would scale
    // the block up and square it some 4e9 times.
    if !norm1.is_finite() {
        return Err(refused(EXP_NORM_CHECK, "the 1-norm must be finite"));
    }
    let squarings = if norm1 > PADE13_THETA {
        (norm1 / PADE13_THETA).log2().ceil().max(0.0) as u32
    } else {
        0
    };
    // An exact power of two, so the scaling is exact and the squaring phase
    // undoes it exactly.
    let scale = real::<T>(2.0_f64.powi(-(squarings as i32)));
    for value in matrix.iter_mut() {
        *value = *value * scale;
    }
    Ok((window, squarings))
}

/// Balances the compact `order x order` block `matrix` and scales it by
/// `2^-s` as [`exp_in_place`] does, and returns `s`: for a backend that
/// computes the rest. If the balancing changed the block, appends to `undo` the
/// two compact matrices `l` and `r` with `exp(matrix) = l exp(balanced) r`.
/// `balance` is scratch.
///
/// # Errors
///
/// The refusals of [`exp_in_place`].
#[cfg(feature = "cuda")]
pub(crate) fn scale_for_exp<T: Scalar>(
    matrix: &mut [T],
    order: usize,
    balance: &mut Vec<T>,
    undo: &mut Vec<T>,
) -> Result<u32, DenseError> {
    balance.clear();
    balance.resize(order, T::ONE);
    let (window, squarings) = scale_in_place(matrix, order, balance)?;
    let (ilo, ihi) = window;
    let unchanged = balance.iter().enumerate().all(|(at, value)| {
        let own = if (ilo..=ihi).contains(&at) { 1 } else { at + 1 };
        value.widen().re == own as f64
    });
    if !unchanged {
        let start = undo.len();
        undo.resize(start + 2 * order * order, T::ZERO);
        let (left, right) = undo[start..].split_at_mut(order * order);
        add_diagonal(left, order, 1.0);
        add_diagonal(right, order, 1.0);
        unbalance_rows(left, order, balance, window);
        unbalance_columns(right, order, balance, window);
    }
    Ok(squarings)
}

/// `|Re z| + |Im z|`, LAPACK's `CABS1` — the magnitude `gebal` sums and
/// compares, and plain `abs` on a real block.
fn abs1<T: Scalar>(value: T) -> f64 {
    let value = value.widen();
    value.re.abs() + value.im.abs()
}

/// `IDAMAX`/`IZAMAX` followed by `ABS` of the element it picked, which is how
/// `gebal` forms `CA`/`RA` (`dgebal.f:343-346`, `zgebal.f:348-351`).
///
/// The two magnitudes are deliberately different and must stay so: `IZAMAX`
/// *selects* by `CABS1 = |Re| + |Im|`, but `ABS` of the selected element is its
/// **modulus**. Collapsing both onto `abs1` would inflate every complex `CA`
/// and `RA` by up to a factor of `sqrt(2)`, which is a factor of the radix in
/// the loop that consumes them.
///
/// `IDAMAX` compares strictly, so ties keep the earliest element; starting the
/// incumbent key at `-inf` reproduces that, including LAPACK's zero for an
/// all-zero span.
fn iamax_modulus<T: Scalar>(values: impl Iterator<Item = T>) -> f64 {
    let mut key = f64::NEG_INFINITY;
    let mut modulus = 0.0;
    for value in values {
        let candidate = abs1(value);
        if candidate > key {
            key = candidate;
            modulus = value.widen().norm();
        }
    }
    modulus
}

/// `DNRM2`/`DZNRM2`: the Euclidean norm, by Blue's three-accumulator scaling
/// (`dnrm2.f90:139-197`, `dznrm2.f90` identically over the interleaved real and
/// imaginary parts), so that a span containing entries near the overflow or
/// underflow threshold still gets an exact-to-rounding answer instead of `inf`
/// or `0`.
///
/// This is the norm `gebal` measures its rows and columns with
/// (`dgebal.f:341-342`), not the `abs1` sum: they order pairs of vectors
/// differently, so the `abs1` sum reaches a different scale vector — on
/// `[0 4 0; 1 0 1; 1 1 0]`, `[1, 1/2, 1]` instead of LAPACK's `[2, 1, 1]`.
///
/// The accumulation is `f64` for every `T`, one step better than the reference
/// (which works in the component type), because the bounds that gate the
/// balancing loop already come from the component type via
/// [`Scalar::SAFE_MINIMUM`]: it is the *factor* that has to be
/// representable in `T`, not the norms it was derived from.
fn nrm2<T: Scalar>(values: impl Iterator<Item = T>) -> f64 {
    // Blue's constants for `f64`: `radix^ceiling((minexponent - 1) / 2)` and
    // friends, `dnrm2.f90:103-110` evaluated at `wp = real64`.
    let tsml = 2.0_f64.powi(-511);
    let tbig = 2.0_f64.powi(486);
    let ssml = 2.0_f64.powi(537);
    let sbig = 2.0_f64.powi(-538);

    let mut notbig = true;
    let mut asml = 0.0_f64;
    let mut amed = 0.0_f64;
    let mut abig = 0.0_f64;
    for value in values {
        let value = value.widen();
        for ax in [value.re.abs(), value.im.abs()] {
            if ax > tbig {
                abig += (ax * sbig) * (ax * sbig);
                notbig = false;
            } else if ax < tsml {
                if notbig {
                    asml += (ax * ssml) * (ax * ssml);
                }
            } else {
                amed += ax * ax;
            }
        }
    }

    let (scale, sum_of_squares) = if abig > 0.0 {
        if amed > 0.0 || amed.is_nan() {
            abig += (amed * sbig) * sbig;
        }
        (1.0 / sbig, abig)
    } else if asml > 0.0 {
        if amed > 0.0 || amed.is_nan() {
            let amed = amed.sqrt();
            let asml = asml.sqrt() / ssml;
            let (smaller, larger) = if asml > amed {
                (amed, asml)
            } else {
                (asml, amed)
            };
            (1.0, larger * larger * (1.0 + (smaller / larger).powi(2)))
        } else {
            (1.0 / ssml, asml)
        }
    } else {
        (1.0, amed)
    };
    scale * sum_of_squares.sqrt()
}

/// LAPACK `dgebal`/`zgebal` with `job = 'B'`, in place on a column-major
/// `order x order` block: the permutation that pushes already-isolated
/// eigenvalues out of the active window, then the radix-2 diagonal similarity
/// that equalizes row and column norms inside it.
///
/// This is the balancing Julia's `LinearAlgebra.exp!` runs before its Padé
/// evaluation and undoes after it (stdlib v1.11 `dense.jl:684` and `769-780`),
/// which is what TensorKit's `exp!` inherits per block, so symtn's general arm
/// runs it too. Both halves of `'B'` are ported because both halves are what
/// `exp!` asks for and what it undoes.
///
/// Returns the **0-based, inclusive** active window `(ilo, ihi)`. `scale` is
/// LAPACK's dual-purpose output: inside the window, the diagonal factor applied
/// to that index; outside it, the **1-based** index the position was exchanged
/// with. The 1-based encoding is LAPACK's and is kept because
/// [`unbalance_rows`] reads both meanings out of the one array — including
/// the corner where a fully isolated block leaves `ilo = ihi = 0` and the lone
/// window entry is the self-exchange `1`, which the undo then reads as the
/// harmless scaling factor `1.0`, exactly as Julia does.
pub(super) fn balance_in_place<T: Scalar>(
    matrix: &mut [T],
    order: usize,
    scale: &mut [T],
) -> (usize, usize) {
    if order == 0 {
        return (0, 0);
    }
    scale.fill(T::ONE);
    let mut k = 0usize;
    let mut l = order - 1;

    // Rows that isolate an eigenvalue, pushed down; then columns that do,
    // pushed left. The exchanges are partial, as in LAPACK: a column swap
    // touches rows `0..=l` and a row swap columns `k..`, leaving the already
    // isolated borders alone.
    loop {
        let isolated = (0..=l)
            .rev()
            .find(|&j| (0..=l).all(|i| i == j || abs1(matrix[j + order * i]) == 0.0));
        let Some(j) = isolated else { break };
        scale[l] = real((j + 1) as f64);
        exchange(matrix, order, j, l, l, k);
        if l == 0 {
            return (0, 0);
        }
        l -= 1;
    }
    loop {
        let isolated =
            (k..=l).find(|&j| (k..=l).all(|i| i == j || abs1(matrix[i + order * j]) == 0.0));
        let Some(j) = isolated else { break };
        scale[k] = real((j + 1) as f64);
        exchange(matrix, order, j, k, l, k);
        k += 1;
    }

    // The iterative scaling, transcribed from `dgebal.f`: at each index, walk
    // the row and column norms towards each other in factors of the radix while
    // neither the scaled quantities nor the accumulated factor can overflow or
    // underflow, and keep the step only if it shrinks their sum by more than
    // `FACTOR`.
    const RADIX: f64 = 2.0;
    const FACTOR: f64 = 0.95;
    // `xLAMCH('S') / xLAMCH('P')` of the *component* type (`dgebal.f:330-333`,
    // `sgebal.f:330-333`), not of `f64` unconditionally: these bounds are what
    // stops the radix loop, so they decide whether the factor it produces is
    // representable in `T`.
    let sfmin1 = T::SAFE_MINIMUM / T::SPACING;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * RADIX;
    let sfmax2 = 1.0 / sfmin2;
    let mut converged = false;
    while !converged {
        converged = true;
        for i in k..=l {
            // `dgebal.f:341-346`. The norms span the whole window including the
            // diagonal — `DNRM2(L-K+1, A(K,I), 1)` is contiguous — while `CA`
            // and `RA` reach outside it, down every row and along every column
            // the similarity will touch.
            let mut c = nrm2((k..=l).map(|row| matrix[row + order * i]));
            let mut r = nrm2((k..=l).map(|column| matrix[i + order * column]));
            let mut ca = iamax_modulus((0..=l).map(|row| matrix[row + order * i]));
            let mut ra = iamax_modulus((k..order).map(|column| matrix[i + order * column]));
            // Guard against a row or column norm that underflowed to zero.
            if c == 0.0 || r == 0.0 {
                continue;
            }
            // `dgebal.f:354-358` bails out on a NaN to avoid an infinite loop.
            // This signature has no error channel to bail through, so the index
            // is skipped instead — same effect on termination, since only a
            // scaling that fired clears `converged`.
            if (c + ca + r + ra).is_nan() {
                continue;
            }
            let mut g = r / RADIX;
            let mut f = 1.0_f64;
            let s = c + r;
            while c < g && f.max(c).max(ca) < sfmax2 && r.min(g).min(ra) > sfmin2 {
                f *= RADIX;
                c *= RADIX;
                ca *= RADIX;
                r /= RADIX;
                g /= RADIX;
                ra /= RADIX;
            }
            g = c / RADIX;
            while g >= r && r.max(ra) < sfmax2 && f.min(c).min(g).min(ca) > sfmin2 {
                f /= RADIX;
                c /= RADIX;
                g /= RADIX;
                ca /= RADIX;
                r *= RADIX;
                ra *= RADIX;
            }
            if c + r >= FACTOR * s {
                continue;
            }
            let total = scale[i].widen().re;
            if f < 1.0 && total < 1.0 && f * total <= sfmin1 {
                continue;
            }
            if f > 1.0 && total > 1.0 && total >= sfmax1 / f {
                continue;
            }
            scale[i] = real(total * f);
            converged = false;
            // `f` is a power of the radix, so both factors are exact and the
            // similarity introduces no rounding of its own.
            let row_factor = real::<T>(1.0 / f);
            let column_factor = real::<T>(f);
            for column in k..order {
                matrix[i + order * column] = matrix[i + order * column] * row_factor;
            }
            for row in 0..=l {
                matrix[row + order * i] = matrix[row + order * i] * column_factor;
            }
        }
    }
    (k, l)
}

/// LAPACK's partial row/column exchange of `j` and `m`: columns over rows
/// `0..=rows`, rows over columns `first_column..`.
fn exchange<T: Copy>(
    matrix: &mut [T],
    order: usize,
    j: usize,
    m: usize,
    rows: usize,
    first_column: usize,
) {
    if j == m {
        return;
    }
    for row in 0..=rows {
        matrix.swap(row + order * j, row + order * m);
    }
    for column in first_column..order {
        matrix.swap(j + order * column, m + order * column);
    }
}

/// The row half of undoing [`balance_in_place`] on an exponentiated block, in
/// the order Julia's `exp!` does it (stdlib v1.11 `dense.jl:769-780`): the
/// diagonal similarity inside the window first, then the exchanges below it in
/// reverse order and the ones above it in forward order — each the reverse of
/// the order they were made in. With [`unbalance_columns`] it is the whole
/// similarity: one multiplies from the left and the other from the right.
fn unbalance_rows<T: Scalar>(
    matrix: &mut [T],
    order: usize,
    scale: &[T],
    (ilo, ihi): (usize, usize),
) {
    for (j, &factor) in scale.iter().enumerate().take(ihi + 1).skip(ilo) {
        for value in matrix[j..].iter_mut().step_by(order) {
            *value = *value * factor;
        }
    }
    for (i, j) in exchanges(scale, (ilo, ihi)) {
        for column in matrix.chunks_exact_mut(order) {
            column.swap(i, j);
        }
    }
}

/// The column half; see [`unbalance_rows`].
fn unbalance_columns<T: Scalar>(
    matrix: &mut [T],
    order: usize,
    scale: &[T],
    (ilo, ihi): (usize, usize),
) {
    for (j, &factor) in scale.iter().enumerate().take(ihi + 1).skip(ilo) {
        // A power of the radix again, so `1 / s` is exact.
        let factor = real::<T>(1.0 / factor.widen().re);
        for value in &mut matrix[order * j..][..order] {
            *value = *value * factor;
        }
    }
    for (i, j) in exchanges(scale, (ilo, ihi)).filter(|(i, j)| i != j) {
        for row in 0..order {
            matrix.swap(row + order * i, row + order * j);
        }
    }
}

/// The exchanges of a balancing with the window `ilo..=ihi`, in the order that
/// undoes them.
fn exchanges<T: Scalar>(
    scale: &[T],
    (ilo, ihi): (usize, usize),
) -> impl Iterator<Item = (usize, usize)> + '_ {
    let below = (0..ilo).rev();
    let above = ihi + 1..scale.len();
    below
        .chain(above)
        .map(|j| (j, scale[j].widen().re as usize - 1))
}

/// `destination = Σ_k coefficient_k * term_k` entry by entry.
fn combine<T: Scalar>(destination: &mut [T], terms: &[(f64, &[T])]) {
    destination.fill(T::ZERO);
    add_terms(destination, terms);
}

/// `destination += Σ_k coefficient_k * term_k` entry by entry.
fn add_terms<T: Scalar>(destination: &mut [T], terms: &[(f64, &[T])]) {
    for (index, value) in destination.iter_mut().enumerate() {
        for (coefficient, term) in terms {
            *value = *value + real::<T>(*coefficient) * term[index];
        }
    }
}

/// `matrix += diagonal * I`.
fn add_diagonal<T: Scalar>(matrix: &mut [T], order: usize, diagonal: f64) {
    for value in matrix.iter_mut().step_by(order + 1) {
        *value = *value + real(diagonal);
    }
}

#[cfg(test)]
#[path = "pade_tests.rs"]
mod tests;
