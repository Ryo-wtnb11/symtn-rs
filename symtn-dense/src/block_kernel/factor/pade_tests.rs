//! The balancing against LAPACK, and the work of one exponential.

use super::*;
use num_complex::Complex32;

/// Purpose: the work is six products (Higham 2005, Table 2.2: `pi_13 = 6`),
/// one solve and `ceil(log2(||A||_1 / theta_13))` squarings of the balanced
/// block: none for `[0 1e16; 1e-16 0]`, whose balanced 1-norm is about 1.1,
/// and `ceil(log2(100 / 5.37)) = 5` for the balanced block `100 [1 0; 0 1]`.
#[test]
fn the_work_is_six_products_one_solve_and_the_squarings() {
    for (mut block, squarings) in [
        ([0.0_f64, 1e-16, 1e16, 0.0], 0),
        ([100.0, 0.0, 0.0, 100.0], 5),
    ] {
        let mut scratch = vec![0.0; scratch_len(2)];
        let (mut products, mut solves) = (0, 0);
        exp_in_place(&mut block, 2, &mut scratch, |step| {
            match step {
                Step::Product(..) => products += 1,
                Step::Solve(..) => solves += 1,
            }
            Ok(())
        })
        .unwrap();
        assert_eq!((products, solves), (6 + squarings, 1));
    }
}

/// Column-major `order x order` block from row-major rows.
fn column_major<T: Scalar>(rows: &[&[T]]) -> Vec<T> {
    let order = rows.len();
    let mut block = vec![real::<T>(0.0); order * order];
    for (row, entries) in rows.iter().enumerate() {
        assert_eq!(entries.len(), order);
        for (column, &entry) in entries.iter().enumerate() {
            block[row + order * column] = entry;
        }
    }
    block
}

/// Asserts `balance_in_place` reproduces `LAPACK.gebal!('B', A)`, whose output
/// is quoted 0-based here: LAPACK's `ilo`/`ihi` are 1-based and inclusive,
/// symtn's are 0-based and inclusive.
fn assert_gebal_matches<D: Scalar>(
    block: &[D],
    order: usize,
    expected_window: (usize, usize),
    expected_scale: &[f64],
    what: &str,
) {
    let mut matrix = block.to_vec();
    let mut scale = vec![real::<D>(0.0); order];
    let window = balance_in_place(&mut matrix, order, &mut scale);
    assert_eq!(window, expected_window, "{what}: window");
    let scale: Vec<_> = scale.iter().map(|value| value.widen().re).collect();
    assert_eq!(scale, expected_scale, "{what}: scale");
}

#[test]
fn balancing_measures_rows_and_columns_with_the_euclidean_norm_like_gebal() {
    // What: `gebal` measures its rows and columns with `DNRM2`
    // (`dgebal.f:341-342`), not with a sum of `abs1`. The fixture is chosen so
    // the two disagree — the `abs1` sum reaches `scale = [1, 1/2, 1]` here,
    // where LAPACK reaches `[2, 1, 1]` — so it is the norm itself under test
    // and not merely the loop around it.
    //
    // Oracle, Julia 1.11.6:
    //
    // ```julia
    // LinearAlgebra.LAPACK.gebal!('B', Float64[0 4 0; 1 0 1; 1 1 0])
    // # (1, 3, [2.0, 1.0, 1.0])
    // ```
    //
    // `Float32` and `ComplexF64` of the same matrix give the same triple, so
    // all three are pinned to the one certified answer.
    let rows: [&[f64]; 3] = [&[0.0, 4.0, 0.0], &[1.0, 0.0, 1.0], &[1.0, 1.0, 0.0]];
    let block = column_major(&rows);
    assert_gebal_matches(
        &block,
        3,
        (0, 2),
        &[2.0, 1.0, 1.0],
        "f64 [0 4 0; 1 0 1; 1 1 0]",
    );

    let single = block.iter().map(|&entry| entry as f32).collect::<Vec<_>>();
    assert_gebal_matches(&single, 3, (0, 2), &[2.0, 1.0, 1.0], "f32 of the same");

    let complex = block
        .iter()
        .map(|&entry| Complex64::new(entry, 0.0))
        .collect::<Vec<_>>();
    assert_gebal_matches(&complex, 3, (0, 2), &[2.0, 1.0, 1.0], "c64 of the same");

    // And the span is the whole window *including* the diagonal:
    // `DNRM2(L-K+1, A(K,I), 1)` is contiguous, it does not skip `A(I,I)`.
    // Dropping the diagonal reaches `[4, 1, 1]` on this second fixture.
    //
    // ```julia
    // LinearAlgebra.LAPACK.gebal!('B', Float64[-4 -1 -9; -1 1 -7; 0 -9 -7])
    // # (1, 3, [2.0, 1.0, 1.0])
    // ```
    let with_diagonal: [&[f64]; 3] = [&[-4.0, -1.0, -9.0], &[-1.0, 1.0, -7.0], &[0.0, -9.0, -7.0]];
    assert_gebal_matches(
        &column_major(&with_diagonal),
        3,
        (0, 2),
        &[2.0, 1.0, 1.0],
        "f64 [-4 -1 -9; -1 1 -7; 0 -9 -7]",
    );
}

#[test]
fn balancing_sizes_a_complex_iamax_element_by_its_modulus() {
    // What: `zgebal` *selects* `CA`/`RA` with `IZAMAX`, which compares
    // `|Re| + |Im|`, but then takes the **modulus** of the element it selected
    // (`zgebal.f:348-351`). The two differ by up to `sqrt(2)`, most of a radix
    // step, so they can stop the scaling loop one factor of two apart.
    //
    // The fixture makes that visible: column 1 isolates an eigenvalue, so the
    // window starts at row 2 while `CA` still scans row 1, letting the entry
    // `(3 + 4i) * 1e271` — `abs1` 7e271, modulus 5e271 — dominate `CA` and land
    // between `sfmax2 / 2` and `sfmax2` after the loop's doublings.
    //
    // Oracle, Julia 1.11.6:
    //
    // ```julia
    // A = ComplexF64[7 (3+4im)*1e271 0; 0 0 1e41; 0 1 0]
    // LinearAlgebra.LAPACK.gebal!('B', copy(A))
    // # (2, 3, [1.0, 1.4757395258967641e20, 0.5])   # 1.4757...e20 == 2^67
    // ```
    //
    // Sizing `CA`/`RA` by `abs1` instead gives `[1, 2^66, 0.25]`.
    let huge = Complex64::new(3.0, 4.0) * 1e271;
    let zero = Complex64::new(0.0, 0.0);
    let rows: [&[Complex64]; 3] = [
        &[Complex64::new(7.0, 0.0), huge, zero],
        &[zero, zero, Complex64::new(1e41, 0.0)],
        &[zero, Complex64::new(1.0, 0.0), zero],
    ];
    assert_gebal_matches(
        &column_major(&rows),
        3,
        (1, 2),
        &[1.0, 2.0_f64.powi(67), 0.5],
        "c64 modulus-vs-abs1 fixture",
    );
}

#[test]
fn balancing_takes_its_machine_bounds_from_the_single_precision_component() {
    // What: `sgebal`/`cgebal` derive `SFMIN1` and friends from `SLAMCH`
    // (`sgebal.f:330`), `dgebal`/`zgebal` from `DLAMCH` (`dgebal.f:330`). Under
    // the double bounds this fixture's radix loop runs to a factor around
    // `2^970`, which is `inf` in `f32`; under the single bounds it stops at
    // `2^102`, which is not.
    //
    // Oracle, Julia 1.11.6:
    //
    // ```julia
    // LinearAlgebra.LAPACK.gebal!('B', Float32[0 3f38; 1f-45 0])
    // # (1, 2, Float32[5.0706024f30, 1.4551915f-11])  # 2^102 and 2^-36
    // ```
    //
    // The same triple certifies `ComplexF32`.
    let rows: [&[f32]; 2] = [&[0.0, 3e38], &[1e-45, 0.0]];
    let expected = [2.0_f64.powi(102), 2.0_f64.powi(-36)];
    assert_gebal_matches(&column_major(&rows), 2, (0, 1), &expected, "f32 edge block");

    let complex = column_major(&rows)
        .iter()
        .map(|&entry| Complex32::new(entry, 0.0))
        .collect::<Vec<_>>();
    assert_gebal_matches(&complex, 2, (0, 1), &expected, "c32 edge block");
}

/// Purpose: a column that isolates an eigenvalue is permuted out of the
/// window and the rest is scaled. Julia 1.11.6:
///
/// ```julia
/// d = [1e8, 1.0, 1e-8]
/// B = [0.0 0.0 1.0; 2.0 3.0 5.0; 1.0 0.0 0.0]
/// A = [B[i, j] * d[i] / d[j] for i in 1:3, j in 1:3]
/// LinearAlgebra.LAPACK.gebal!('B', copy(A))
/// # (2, 3, [2.0, 9.007199254740992e15, 1.0])       # 9.007...e15 == 2^53
/// ```
#[test]
fn balancing_permutes_and_scales() {
    let d = [1e8_f64, 1.0, 1e-8];
    let b = [[0.0_f64, 0.0, 1.0], [2.0, 3.0, 5.0], [1.0, 0.0, 0.0]];
    let rows: [[f64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| b[i][j] * d[i] / d[j]));
    assert_gebal_matches(
        &column_major(&[&rows[0], &rows[1], &rows[2]]),
        3,
        (1, 2),
        &[2.0, 2.0_f64.powi(53), 1.0],
        "the permuting-and-scaling fixture",
    );
}

/// `2^s l b r` is the block again for the balanced and scaled block `b`: the
/// factors undo the balancing, and there are none when it changed nothing.
#[cfg(feature = "cuda")]
#[test]
fn the_undo_factors_restore_the_block() {
    let multiply = |a: &[f64], b: &[f64], n: usize| -> Vec<f64> {
        let entry = |at: usize| {
            (0..n)
                .map(|k| a[at % n + n * k] * b[k + n * (at / n)])
                .sum()
        };
        (0..n * n).map(entry).collect()
    };
    let cases: [(&[f64], usize, u32, bool); 5] = [
        (&[1.0, 2.0, 3.0, 4.0], 2, 1, false),
        (&[100.0, 0.0, 0.0, 100.0], 2, 5, false),
        (&[0.0, 3.0, 0.0, 0.0], 2, 0, true),
        (&[0.0, 1e-16, 1e16, 0.0], 2, 0, true),
        // `[0 0 64; 2 3 5; 0.5 0 0]`: the second index is isolated, then the
        // first is scaled by 8, the least `f = 2^k` with `0.5 f^2 >= 64 / 2`.
        // Its column becomes `(0, 16, 4)`, and `20 / 2^2 < 5.37 < 20 / 2`.
        (&[0.0, 2.0, 0.5, 0.0, 3.0, 0.0, 64.0, 5.0, 0.0], 3, 2, true),
    ];
    let (mut balance, mut undo) = (Vec::new(), Vec::new());
    for (block, order, squarings, changed) in cases {
        let start = undo.len();
        let mut own = block.to_vec();
        let count = scale_for_exp(&mut own, order, &mut balance, &mut undo).unwrap();
        assert_eq!(count, squarings, "{block:?}");
        assert_eq!(undo.len() > start, changed, "{block:?}");
        if changed {
            let (left, right) = undo[start..].split_at(order * order);
            own = multiply(&multiply(left, &own, order), right, order);
        }
        let scale = 2.0_f64.powi(count as i32);
        let restored: Vec<_> = own.iter().map(|value| value * scale).collect();
        assert_eq!(restored, block);
    }
}
