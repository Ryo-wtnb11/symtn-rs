//! Polar decomposition tests.

use super::*;
#[cfg(test)]
use crate::su2::{su2_rule, Su2Rule};

#[test]
#[expect(
    clippy::arc_with_non_send_sync,
    reason = "the checked Generic API requires Arc identity while Cell is a single-threaded call spy"
)]
fn checked_generic_polar_covers_scalar_maps() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: a rank-zero tensor map is a one-by-one vacuum-sector matrix for
    // both left and right polar decomposition.
    let provider = Arc::new(LateGenericSpy {
        rule: FactorGenericRule,
        fail_at: usize::MAX,
        calls: Cell::new(0),
        identity: FactorGenericRule.rule_identity(),
    });
    let empty = FusionProductSpace::new(std::iter::empty::<SectorLeg>());
    let homspace = FusionTreeHomSpace::new(empty.clone(), empty);
    let space = BoundDynamicFusionMapSpace::from_final_homspace_generic_checked(
        Arc::clone(&provider),
        homspace,
    )
    .unwrap();
    let data: [f64; 1] = [-3.0];
    let input = BoundDynamicTensorRef::try_new(&space, &data).unwrap();
    let mut dense = symtn_dense::DefaultDenseExecutor::new();

    let LeftPolar {
        w: left_w,
        p: left_p,
    } = left_polar_dyn_checked_generic(engine, &mut dense, &input).unwrap();
    let RightPolar {
        p: right_p,
        wh: right_w,
    } = right_polar_dyn_checked_generic(engine, &mut dense, &input).unwrap();
    assert!(Arc::ptr_eq(left_w.space().provider_arc(), &provider));
    assert!(Arc::ptr_eq(left_p.space().provider_arc(), &provider));
    assert!((left_w.data()[0].abs() - 1.0).abs() < 1.0e-12);
    assert!((right_w.data()[0].abs() - 1.0).abs() < 1.0e-12);
    assert!((left_p.data()[0] - 3.0).abs() < 1.0e-12);
    assert!((right_p.data()[0] - 3.0).abs() < 1.0e-12);
    assert!((left_w.data()[0] * left_p.data()[0] - data[0]).abs() < 1.0e-12);
    assert!((right_p.data()[0] * right_w.data()[0] - data[0]).abs() < 1.0e-12);
}

#[test]
fn polar_rejects_wrong_rectangular_direction_before_dense_execution() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: invalid left/right directions are rejected before any sector SVD starts.
    let rule = ZNFusionRule::new(2).unwrap();
    for (operation, rows, cols) in [("left_polar", 2, 3), ("right_polar", 3, 2)] {
        let tensor = rectangular_svd_tensor(rows, cols);
        let mut dense = ScriptedExecutor::new(RejectExecutorCalls);
        let result = if operation == "left_polar" {
            left_polar(
                engine,
                &mut dense,
                &bound_tensor_ref!(Arc::new(rule.clone()), &tensor),
            )
            .map(drop)
        } else {
            right_polar(
                engine,
                &mut dense,
                &bound_tensor_ref!(Arc::new(rule.clone()), &tensor),
            )
            .map(drop)
        };

        assert!(matches!(
            result,
            Err(OperationError::InvalidArgument { message })
                if message.contains(operation)
                    && message.contains("coupled-sector")
        ));
    }
}

fn assert_polar_direction_error_before_dense(tensor: &TestTensor<f64>, left: bool) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let before = tensor.data().to_vec();
    let mut dense = ScriptedExecutor::new(RejectExecutorCalls);
    let input = bound_tensor(Arc::new(U1FusionRule), tensor);
    let error = if left {
        left_polar(engine, &mut dense, &input.as_ref()).unwrap_err()
    } else {
        right_polar(engine, &mut dense, &input.as_ref()).unwrap_err()
    };
    let operation = if left { "left_polar" } else { "right_polar" };
    assert!(matches!(
        error,
        OperationError::InvalidArgument { message }
            if message.contains(operation) && message.contains("coupled-sector")
    ));
    assert_eq!(tensor.data(), before);
}

fn assert_valid_unmatched_left_polar(tensor: &TestTensor<f64>) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let provider = Arc::new(U1FusionRule);
    let input = bound_tensor(Arc::clone(&provider), tensor);
    let mut dense = symtn_dense::DefaultDenseExecutor::new();
    let mut context = default_context();
    let LeftPolar {
        w: isometry,
        p: positive,
    } = left_polar(engine, &mut dense, &input.as_ref()).unwrap();

    assert!(Arc::ptr_eq(isometry.space().provider_arc(), &provider));
    assert!(Arc::ptr_eq(positive.space().provider_arc(), &provider));
    let reconstructed = crate::compose::compose(
        engine,
        &mut context,
        provider.as_ref(),
        &isometry,
        &positive,
    )
    .unwrap();
    assert_svd_blocks_match(tensor, &reconstructed);
    let adjoint = adjoint(provider.as_ref(), &isometry).unwrap();
    let gram =
        crate::compose::compose(engine, &mut context, provider.as_ref(), &adjoint, &isometry)
            .unwrap();
    assert_identity_matrices(&dense_sector_matrices(1, &gram));
    assert_identity_matrices(&dense_sector_matrices(1, &positive));
}

fn assert_valid_unmatched_right_polar(tensor: &TestTensor<f64>) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let provider = Arc::new(U1FusionRule);
    let input = bound_tensor(Arc::clone(&provider), tensor);
    let mut dense = symtn_dense::DefaultDenseExecutor::new();
    let mut context = default_context();
    let RightPolar {
        p: positive,
        wh: isometry,
    } = right_polar(engine, &mut dense, &input.as_ref()).unwrap();

    assert!(Arc::ptr_eq(positive.space().provider_arc(), &provider));
    assert!(Arc::ptr_eq(isometry.space().provider_arc(), &provider));
    let reconstructed = crate::compose::compose(
        engine,
        &mut context,
        provider.as_ref(),
        &positive,
        &isometry,
    )
    .unwrap();
    assert_svd_blocks_match(tensor, &reconstructed);
    let adjoint = adjoint(provider.as_ref(), &isometry).unwrap();
    let gram =
        crate::compose::compose(engine, &mut context, provider.as_ref(), &isometry, &adjoint)
            .unwrap();
    assert_identity_matrices(&dense_sector_matrices(1, &gram));
    assert_identity_matrices(&dense_sector_matrices(1, &positive));
}

#[test]
fn polar_complete_dimension_preflight_handles_unmatched_and_disjoint_support() {
    // What: side-only sectors participate as rows x 0 or 0 x columns, so only
    // the direction whose isometry law is structurally possible is accepted.
    let codomain_only = u1_cross_space_map::<f64>(&[(0, 2), (1, 3)], &[(0, 2)]);
    assert_valid_unmatched_left_polar(&codomain_only);
    assert_polar_direction_error_before_dense(&codomain_only, false);

    let domain_only = u1_cross_space_map::<f64>(&[(0, 2)], &[(0, 2), (1, 3)]);
    assert_valid_unmatched_right_polar(&domain_only);
    assert_polar_direction_error_before_dense(&domain_only, true);

    let disjoint = u1_cross_space_map::<f64>(&[(1, 2)], &[(0, 3)]);
    assert_polar_direction_error_before_dense(&disjoint, true);
    assert_polar_direction_error_before_dense(&disjoint, false);
}

#[test]
fn polar_complete_dimension_preflight_handles_empty_sides_and_empty_products() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: an empty smaller side remains a valid vacuous isometry, while an
    // empty larger side is rejected; rank-zero products still carry vacuum.
    let empty_codomain = u1_cross_space_map::<f64>(&[], &[(0, 2)]);
    assert_polar_direction_error_before_dense(&empty_codomain, true);
    let mut dense = ScriptedExecutor::new(RejectExecutorCalls);
    right_polar(
        engine,
        &mut dense,
        &bound_tensor_ref!(Arc::new(U1FusionRule), &empty_codomain),
    )
    .unwrap();

    let empty_domain = u1_cross_space_map::<f64>(&[(0, 2)], &[]);
    assert_polar_direction_error_before_dense(&empty_domain, false);
    let mut dense = ScriptedExecutor::new(RejectExecutorCalls);
    left_polar(
        engine,
        &mut dense,
        &bound_tensor_ref!(Arc::new(U1FusionRule), &empty_domain),
    )
    .unwrap();

    let empty = u1_cross_space_map::<f64>(&[], &[]);
    let mut dense = ScriptedExecutor::new(RejectExecutorCalls);
    let input = bound_tensor(Arc::new(U1FusionRule), &empty);
    left_polar(engine, &mut dense, &input.as_ref()).unwrap();
    right_polar(engine, &mut dense, &input.as_ref()).unwrap();

    let rule = U1FusionRule;
    let homspace =
        FusionTreeHomSpace::new(FusionProductSpace::new([]), FusionProductSpace::new([]));
    let space = DynamicFusionMapSpace::from_final_homspace(&rule, homspace).unwrap();
    let scalar = TestTensor::<f64>::from_vec_with_fusion_space(vec![2.0], space).unwrap();
    let mut dense = symtn_dense::DefaultDenseExecutor::new();
    let input = bound_tensor(Arc::new(rule), &scalar);
    // `P = (sqrt(S) Vh)^H (sqrt(S) Vh)` (MAK `PolarViaSVD`): `sqrt(2)^2`
    // rounds, so `P` is `2` to one ulp.
    let LeftPolar { w, p } = left_polar(engine, &mut dense, &input.as_ref()).unwrap();
    assert_eq!(w.data(), &[1.0]);
    numerics::assert_slices_close("left P", p.data(), &[2.0], 1);
    let RightPolar { p, wh: w } = right_polar(engine, &mut dense, &input.as_ref()).unwrap();
    numerics::assert_slices_close("right P", p.data(), &[2.0], 1);
    assert_eq!(w.data(), &[1.0]);
}

#[test]
fn polar_second_sector_failure_leaves_the_source_unchanged() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: a later dense failure publishes no factors and cannot mutate the
    // borrowed source, in either direction. Sectors stream, so the first
    // sector's products run before the second SVD fails.
    let canonical = u1_cross_space_map::<f64>(&[(0, 2), (1, 2)], &[(0, 2), (1, 2)]);
    let tensor = canonical;
    let before = tensor.data().to_vec();
    let input = bound_tensor(Arc::new(U1FusionRule), &tensor);
    let fail_at = 2;
    for left in [true, false] {
        let mut dense = ScriptedExecutor::<MatrixFunctionCallSpy>::default();
        dense.script.fail(
            &[Op::Svd, Op::SvdInto],
            Some(fail_at),
            "svd_into",
            "injected second-sector failure",
        );
        let compact_svd_copy_rec = crate::probe::record();
        let result = if left {
            left_polar(engine, &mut dense, &input.as_ref()).map(drop)
        } else {
            right_polar(engine, &mut dense, &input.as_ref()).map(drop)
        };
        assert!(matches!(result, Err(OperationError::Dense(_))));
        assert_eq!(dense.counts().of(&[Op::Svd, Op::SvdInto]), fail_at);
        assert_eq!(tensor.data(), before);
        // The canonical input is read in place; no SVD factor is laid out.
        assert_eq!(compact_svd_copy_rec.compact_svd_copy(), Default::default());
    }
}

/// An SU(2) map with two legs of spins {0, 1/2} on each side, degeneracy 2
/// on the long side and 1 on the short side: `tall` has the long side as
/// codomain, so every coupled-sector matrix has at least as many rows as
/// columns; otherwise the sides are swapped. Spins 0 and 1/2 each stack two
/// trees on both sides, so `P` has several trees per sector too.
fn su2_polar_input<D: FactorScalar>(
    tall: bool,
    value: fn(f64, f64) -> D,
) -> BoundTensorMap<Su2Rule, D> {
    let rule = su2_rule();
    let side = |degeneracy| {
        let leg = || {
            SectorLeg::new(
                [0, 1].map(|twice| (symtn_core::SectorId::new(twice), degeneracy)),
                false,
            )
        };
        FusionProductSpace::new([leg(), leg()])
    };
    let (long, short) = (side(2), side(1));
    let homspace = if tall {
        FusionTreeHomSpace::new(long, short)
    } else {
        FusionTreeHomSpace::new(short, long)
    };
    let space = DynamicFusionMapSpace::from_final_homspace(&rule, homspace).unwrap();
    let data = (0..space.required_len())
        .map(|index| {
            value(
                ((index * 11 + 5) % 29) as f64 * 0.25 - 3.0,
                ((index * 7 + 3) % 17) as f64 * 0.25 - 2.0,
            )
        })
        .collect();
    let tensor = TestTensor::<D>::from_vec_with_fusion_space(data, space).unwrap();
    bound_tensor(Arc::new(rule), &tensor)
}

/// Column-major dense matrix of one coupled sector, widened to `Complex64`.
struct SectorMatrix {
    rows: usize,
    cols: usize,
    data: Vec<Complex64>,
}

impl SectorMatrix {
    fn identity(n: usize) -> Self {
        let mut data = vec![Complex64::zero(); n * n];
        (0..n).for_each(|i| data[i + n * i] = Complex64::new(1.0, 0.0));
        Self {
            rows: n,
            cols: n,
            data,
        }
    }

    fn adjoint(&self) -> Self {
        let mut data = vec![Complex64::zero(); self.data.len()];
        for col in 0..self.cols {
            for row in 0..self.rows {
                data[col + self.cols * row] = self.data[row + self.rows * col].conj();
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        assert_eq!(self.cols, rhs.rows);
        let mut data = vec![Complex64::zero(); self.rows * rhs.cols];
        for col in 0..rhs.cols {
            for k in 0..self.cols {
                for row in 0..self.rows {
                    data[row + self.rows * col] +=
                        self.data[row + self.rows * k] * rhs.data[k + rhs.rows * col];
                }
            }
        }
        Self {
            rows: self.rows,
            cols: rhs.cols,
            data,
        }
    }

    fn assert_close(&self, expected: &Self, what: &str) {
        assert_eq!(
            (self.rows, self.cols),
            (expected.rows, expected.cols),
            "{what}"
        );
        for (index, (x, y)) in self.data.iter().zip(&expected.data).enumerate() {
            assert!((x - y).norm() < 1e-10, "{what} [{index}]: {x} vs {y}");
        }
    }

    /// Positive definite iff every pivot of the Hermitian `L D Lᴴ`
    /// elimination is positive (a singular `P` would give a zero pivot).
    fn assert_positive_definite(&self, what: &str) {
        let n = self.rows;
        let mut m = self.data.clone();
        for k in 0..n {
            let pivot = m[k + n * k];
            assert!(
                pivot.re > 1e-8 && pivot.im.abs() < 1e-10,
                "{what}: pivot {k} = {pivot}"
            );
            for col in k + 1..n {
                for row in k + 1..n {
                    let update = m[row + n * k] * m[k + n * col] / pivot;
                    m[row + n * col] -= update;
                }
            }
        }
    }
}

/// Every stored coupled-sector matrix of `(space, data)`.
fn sector_matrices<R, D: FactorScalar>(
    space: &BoundDynamicFusionMapSpace<R>,
    data: &[D],
) -> Vec<(SectorId, SectorMatrix)> {
    let space = space.space();
    let regions = space
        .structure()
        .coupled_sector_regions(space.nout())
        .unwrap()
        .expect("fresh layouts are coupled-sector tilings");
    regions
        .iter()
        .map(|region| {
            let data = data[region.range()]
                .iter()
                .map(|value| value.widen_complex())
                .collect();
            let (rows, cols) = (region.rows(), region.cols());
            (region.coupled(), SectorMatrix { rows, cols, data })
        })
        .collect()
}

/// Checks the polar laws sector by sector against `source`: a left polar
/// `A = W P` with `Wᴴ W = 1`, or a right polar `A = P Wh` with
/// `Wh Whᴴ = 1`; in both `P` is Hermitian positive definite (the inputs
/// have full rank). Returns how many sectors were checked.
fn assert_polar_laws<D: FactorScalar>(
    source: &BoundTensorMap<Su2Rule, D>,
    w: &BoundDynFactor<Su2Rule, D>,
    p: &BoundDynFactor<Su2Rule, D>,
    left: bool,
) -> usize {
    let a = sector_matrices(source.space(), source.data());
    let p = sector_matrices(p.space(), p.data());
    let mut checked = 0;
    for (sector, w) in sector_matrices(w.space(), w.data()) {
        let find = |matrices: &[(SectorId, SectorMatrix)]| {
            matrices.iter().position(|(other, _)| *other == sector)
        };
        let a = &a[find(&a).expect("every W sector is stored in A")].1;
        let p = &p[find(&p).expect("every W sector has a P block")].1;
        let what = format!("{sector:?}");
        if left {
            w.mul(p).assert_close(a, &format!("W P = A in {what}"));
            w.adjoint()
                .mul(&w)
                .assert_close(&SectorMatrix::identity(w.cols), &format!("Wᴴ W in {what}"));
        } else {
            p.mul(&w).assert_close(a, &format!("P Wh = A in {what}"));
            w.mul(&w.adjoint()).assert_close(
                &SectorMatrix::identity(w.rows),
                &format!("Wh Whᴴ in {what}"),
            );
        }
        p.assert_close(&p.adjoint(), &format!("P = Pᴴ in {what}"));
        p.assert_positive_definite(&format!("P in {what}"));
        checked += 1;
    }
    checked
}

fn check_polar_laws_on_su2<D: FactorScalar>(value: fn(f64, f64) -> D) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    type Mf = symtn_core::MultiplicityFreeAdmissionMode;
    let dense_factor = |output| match output {
        FactorOutput::Dense(factor) => factor,
        FactorOutput::Diagonal { .. } | FactorOutput::DenseAdjoint(_) => {
            panic!("a dense source has dense polar factors")
        }
    };
    fn parent<D>(bound: &BoundTensorMap<Su2Rule, D>) -> BoundDynamicTensorRef<'_, Su2Rule, D> {
        BoundDynamicTensorRef::try_new(bound.space(), bound.data()).unwrap()
    }
    let source = |bound| FactorSource::Dense(parent(bound));
    fn adjoint_of<D>(bound: &BoundTensorMap<Su2Rule, D>) -> FactorSource<'_, Su2Rule, D> {
        FactorSource::AdjointOf {
            parent: BoundDynamicTensorRef::try_new(bound.space(), bound.data()).unwrap(),
        }
    }
    let mut dense = symtn_dense::DefaultDenseExecutor::new();
    let (tall, wide) = (su2_polar_input(true, value), su2_polar_input(false, value));

    let LeftPolar { w, p } =
        factor::<Mf, _, _, _, _>(engine, &mut dense, op::LeftPolar, source(&tall)).unwrap();
    assert_eq!(
        assert_polar_laws(&tall, &dense_factor(w), &dense_factor(p), true),
        3
    );
    let RightPolar { p, wh } =
        factor::<Mf, _, _, _, _>(engine, &mut dense, op::RightPolar, source(&wide)).unwrap();
    assert_eq!(
        assert_polar_laws(&wide, &dense_factor(wh), &dense_factor(p), false),
        3
    );

    // A lazy adjoint is factored as the dense parent in the opposite
    // direction: the view `wideᴴ` is tall, so its left polar is the
    // parent's right polar with `w = whᴴ`, and `tallᴴ`'s right polar is the
    // parent's left with `wh = wᴴ`.
    let LeftPolar {
        w: FactorOutput::DenseAdjoint(wh),
        p: FactorOutput::Dense(p),
    } = factor::<Mf, _, _, _, _>(engine, &mut dense, op::LeftPolar, adjoint_of(&wide)).unwrap()
    else {
        panic!("a lazy adjoint's left polar adjoints the parent's isometry")
    };
    assert_eq!(assert_polar_laws(&wide, &wh, &p, false), 3);
    let RightPolar {
        p: FactorOutput::Dense(p),
        wh: FactorOutput::DenseAdjoint(w),
    } = factor::<Mf, _, _, _, _>(engine, &mut dense, op::RightPolar, adjoint_of(&tall)).unwrap()
    else {
        panic!("a lazy adjoint's right polar adjoints the parent's isometry")
    };
    assert_eq!(assert_polar_laws(&tall, &w, &p, true), 3);

    // A view whose shape forbids the requested direction is refused under
    // the view's operation name, not the parent's.
    for (left, parent_bound) in [(true, &tall), (false, &wide)] {
        let error = if left {
            factor::<Mf, _, _, _, _>(engine, &mut dense, op::LeftPolar, adjoint_of(parent_bound))
                .map(drop)
        } else {
            factor::<Mf, _, _, _, _>(engine, &mut dense, op::RightPolar, adjoint_of(parent_bound))
                .map(drop)
        }
        .unwrap_err();
        let operation = if left { "left_polar" } else { "right_polar" };
        assert!(matches!(
            error,
            OperationError::InvalidArgument { message } if message.starts_with(operation)
        ));
    }
}

#[test]
fn polar_factors_are_isometric_and_hermitian_positive_on_both_sides() {
    // What: on non-Abelian SU(2) with multi-tree sectors on both sides,
    // both polar directions and both lazy-adjoint seams return
    // `A = W P` / `A = P Wh` with an isometric `W` and a Hermitian positive
    // definite `P`, for real and complex data.
    check_polar_laws_on_su2::<f64>(|re, _| re);
    check_polar_laws_on_su2(Complex64::new);
}

/// Purpose: the eigenbasis route's `W` and `P` are bit for bit those of the
/// plain polar, and its `vh`, `s` (on `P`'s space, `s` on the block
/// diagonal) satisfy `vh vhᴴ = 1` and `vhᴴ s vh = P` per coupled sector, on
/// SU(2) multi-tree sectors, both directions, real and complex.
fn check_polar_eigenbasis<D: FactorScalar>(value: fn(f64, f64) -> D) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    type Mf = symtn_core::MultiplicityFreeAdmissionMode;
    let dense_factor = |output| match output {
        FactorOutput::Dense(factor) => factor,
        FactorOutput::Diagonal { .. } | FactorOutput::DenseAdjoint(_) => {
            panic!("a dense source has dense polar factors")
        }
    };
    let mut dense = symtn_dense::DefaultDenseExecutor::new();
    for right in [false, true] {
        let input = su2_polar_input(!right, value);
        let source = || {
            FactorSource::Dense(
                BoundDynamicTensorRef::try_new(input.space(), input.data()).unwrap(),
            )
        };
        let plain: [BoundDynFactor<Su2Rule, D>; 2] = if right {
            let RightPolar { p, wh } =
                factor::<Mf, _, _, _, _>(engine, &mut dense, op::RightPolar, source()).unwrap();
            [dense_factor(p), dense_factor(wh)]
        } else {
            let LeftPolar { w, p } =
                factor::<Mf, _, _, _, _>(engine, &mut dense, op::LeftPolar, source()).unwrap();
            [dense_factor(w), dense_factor(p)]
        };
        let [first, second, vh, s] =
            factor::<Mf, _, _, _, _>(engine, &mut dense, op::PolarEigenbasis { right }, source())
                .unwrap()
                .map(dense_factor);
        let bits = |data: &[D]| {
            data.iter()
                .map(|v| {
                    let z = v.widen_complex();
                    (z.re.to_bits(), z.im.to_bits())
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(first.data()), bits(plain[0].data()), "right {right}");
        assert_eq!(bits(second.data()), bits(plain[1].data()), "right {right}");
        let p = if right { &first } else { &second };
        assert!(vh.space().space() == p.space().space() && s.space().space() == p.space().space());
        let blocks = |f: &BoundDynFactor<Su2Rule, D>| sector_matrices(f.space(), f.data());
        let (p, vh, s) = (blocks(p), blocks(&vh), blocks(&s));
        assert!(!p.is_empty());
        for (((sector, p), (_, vh)), (_, s)) in p.iter().zip(&vh).zip(&s) {
            let what = format!("right {right} {sector:?}");
            vh.mul(&vh.adjoint()).assert_close(
                &SectorMatrix::identity(vh.rows),
                &format!("vh vhᴴ in {what}"),
            );
            vh.adjoint()
                .mul(s)
                .mul(vh)
                .assert_close(p, &format!("vhᴴ s vh in {what}"));
            let n = s.rows;
            for col in 0..n {
                for row in 0..n {
                    let value = s.data[row + n * col];
                    assert!(
                        row == col && value.re >= 0.0 && value.im == 0.0
                            || value == Complex64::zero(),
                        "{what}"
                    );
                }
            }
        }
    }
}

#[test]
fn polar_eigenbasis_keeps_the_polar_bits() {
    check_polar_eigenbasis::<f64>(|re, _| re);
    check_polar_eigenbasis(Complex64::new);
}

#[test]
fn polar_validates_every_sector_before_direct_svd_execution() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // What: a later invalid sector prevents SVD of an earlier valid sector.
    let rule = ZNFusionRule::new(2).unwrap();
    let direct = mixed_rectangular_tensor((4, 2), (1, 3));
    let direct_bound = bound_tensor(Arc::new(rule.clone()), &direct);
    crate::factorize::compact_factor_plan_for_test(direct_bound.space()).unwrap();
    let mut dense = ScriptedExecutor::<SvdCallSpy>::default();
    let direct_error = left_polar(engine, &mut dense, &direct_bound.as_ref()).unwrap_err();
    assert!(matches!(
        direct_error,
        OperationError::InvalidArgument { message }
            if message.contains("left_polar")
                && message.contains("coupled-sector")
    ));
    assert_eq!(dense.counts().svd, 0);
}
