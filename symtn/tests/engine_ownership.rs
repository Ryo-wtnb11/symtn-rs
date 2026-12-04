//! The caller's engine owns every resource an operation runs on.
//!
//! - One configuration (engine width, inputs) gives identical bits on every
//!   repetition, at widths 1, 4 and 8; across widths the results agree to
//!   the numerical tolerance only.
//! - Two engines on two threads, sharing one Runtime and its tensors, run at
//!   the same time and both return the bits of the same width run alone.
//! - A broken engine is refused with a typed error; symtn does not fall back
//!   to a serial engine of its own.

use crate::su2::{su2_irrep, su2_rule, Su2Rule};
use std::sync::{Arc, Barrier};
use symtn::typed::Dest;

use symtn::sector::{ProductSector, U1FusionRule, U1Irrep};
use symtn::typed::{
    ContractSpec, CpuEngine, Direction, Engine, ExecContext, GradedSpace, HermitianTol, LeftPolar,
    Pool, Runtime, TensorMap,
};

use crate::common::ErrorKind as _;
use crate::numerics;

type U1Su2 = symtn::sector::ProductFusionRule<U1FusionRule, Su2Rule>;

/// U(1) x SU(2) with degeneracies large enough that a threaded engine has
/// real work to split in the recoupling replay, the contraction and the
/// factorization.
fn space() -> GradedSpace<U1Su2> {
    space_with([18, 14, 14, 12])
}

fn space_with(degeneracies: [usize; 4]) -> GradedSpace<U1Su2> {
    let provider = Arc::new(U1Su2::try_new(U1FusionRule, su2_rule()).unwrap());
    let sector =
        |q, twice_spin| ProductSector::new(U1Irrep::new(q).unwrap(), su2_irrep(twice_spin));
    GradedSpace::try_new(
        provider,
        [
            (sector(0, 0), degeneracies[0]),
            (sector(1, 1), degeneracies[1]),
            (sector(-1, 1), degeneracies[2]),
            (sector(0, 2), degeneracies[3]),
        ],
    )
    .unwrap()
}

fn engine(threads: usize) -> CpuEngine {
    if threads == 1 {
        CpuEngine::serial()
    } else {
        CpuEngine::new(Pool::builder().threads(threads).build().unwrap())
    }
}

/// A permute, a contraction and a compact SVD of `t`, as one payload.
fn workload(engine: &mut dyn ExecContext, t: &TensorMap<U1Su2, f64>) -> Vec<f64> {
    let permuted = t.permute(engine, &[2, 0], &[1]).unwrap();
    let adjoint = t.adjoint(engine).unwrap();
    let gram = t.compose(engine, &adjoint).unwrap();
    let svd = t.svd_compact(engine, &[0, 1], &[2]).unwrap();
    let mut out = permuted.dense_data().unwrap().to_vec();
    out.extend_from_slice(gram.dense_data().unwrap());
    for entry in svd.s.diagview(engine).unwrap() {
        out.extend_from_slice(&entry.values);
    }
    out
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|x| x.to_bits()).collect()
}

fn fixture(runtime: &Runtime) -> TensorMap<U1Su2, f64> {
    let v = space();
    TensorMap::rand_with_seed(&mut CpuEngine::serial(), runtime, [&v, &v], [&v], 1531).unwrap()
}

#[test]
fn one_configuration_repeats_its_bits_at_every_width() {
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    let t = fixture(&runtime);
    let serial = workload(&mut CpuEngine::serial(), &t);
    for threads in [1, 4, 8] {
        let what = format!("width {threads}");
        let (first, second) = {
            let mut repeated = engine(threads);
            (workload(&mut repeated, &t), workload(&mut repeated, &t))
        };
        let fresh = workload(&mut engine(threads), &t);
        assert_eq!(bits(&first), bits(&second), "{what}: repeated call");
        assert_eq!(bits(&first), bits(&fresh), "{what}: fresh engine");
        numerics::assert_slices_close(&format!("{what} vs 1"), &first, &serial, 64);
    }
}

/// The eigh, eigh-values, svd-values, pinv, qr, trace, general eig, lq,
/// full qr, left null space, left polar and Hermitian exp outputs of `t`, as
/// one payload each, so a width that splits the block scheduler differently
/// shows in any of them.
fn other_ops(engine: &mut dyn Engine, t: &TensorMap<U1Su2, f64>) -> [Vec<f64>; 12] {
    let adjoint = t.adjoint(engine).unwrap();
    let gram = t.compose(engine, &adjoint).unwrap();
    let eigh = gram
        .eigh_full(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    // The eigenvectors of a degenerate eigenvalue are a free basis; the
    // spectrum and the reconstruction `V D Vᴴ` are gauge-free.
    let mut eigh_out = Vec::new();
    for entry in eigh.d.diagview(engine).unwrap() {
        eigh_out.extend_from_slice(&entry.values);
    }
    let eigh_v_adjoint = eigh.v.adjoint(engine).unwrap();
    let reconstructed = eigh
        .v
        .compose(engine, &eigh.d)
        .unwrap()
        .compose(engine, &eigh_v_adjoint)
        .unwrap();
    eigh_out.extend_from_slice(reconstructed.dense_data().unwrap());
    let mut eigh_vals_out = Vec::new();
    for entry in gram
        .eigh_vals(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap()
    {
        eigh_vals_out.extend_from_slice(&entry.values);
    }
    let mut svd_vals_out = Vec::new();
    for entry in t.svd_vals(engine, &[0, 1], &[2]).unwrap() {
        svd_vals_out.extend_from_slice(&entry.values);
    }
    let pinv_out = t
        .pinv(engine, &[0, 1], &[2], 1e-12)
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    let qr = t.qr_compact(engine, &[0, 1], &[2]).unwrap();
    let mut qr_out = qr.q.dense_data().unwrap().to_vec();
    qr_out.extend_from_slice(qr.r.dense_data().unwrap());
    let traced = gram.trace_pairs(engine, &[(0, 2)]).unwrap();
    // General eig of the domain gram, whose blocks have simple spectra: the
    // spectrum and the reconstruction `V D V⁻¹` are gauge-free.
    let cogram = adjoint.compose(engine, t).unwrap();
    let eig = cogram.eig_full(engine, &[0], &[1]).unwrap();
    let inverse = eig.v.inv(engine, &[0], &[1]).unwrap();
    let reconstructed = eig
        .v
        .compose(engine, &eig.d)
        .unwrap()
        .compose(engine, &inverse)
        .unwrap();
    let mut eig_out = Vec::new();
    for entry in cogram.eig_vals(engine, &[0], &[1]).unwrap() {
        eig_out.extend(entry.values.iter().flat_map(|value| [value.re, value.im]));
    }
    eig_out.extend(
        reconstructed
            .dense_data()
            .unwrap()
            .iter()
            .flat_map(|value| [value.re, value.im]),
    );
    // LQ's factors are unique only for a nonsingular leading triangular
    // factor; the reconstruction `L Q` is gauge-free.
    let lq = t.lq_compact(engine, &[0], &[1, 2]).unwrap();
    let lq_out =
        lq.l.compose(engine, &lq.q)
            .unwrap()
            .dense_data()
            .unwrap()
            .to_vec();
    // The complement columns of the full `Q` and the null basis are free;
    // the reconstruction `Q R` and the projector `N Nᴴ` are not.
    let full = t.qr_full(engine, &[0, 1], &[2]).unwrap();
    let qr_full_out = full
        .q
        .compose(engine, &full.r)
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    let null = t.left_null(engine, &[0, 1], &[2]).unwrap();
    let null_adjoint = null.adjoint(engine).unwrap();
    let null_out = null
        .compose(engine, &null_adjoint)
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    // `t`'s blocks have full column rank, so both polar factors are unique.
    let LeftPolar { w, p } = t.left_polar(engine, &[0, 1], &[2]).unwrap();
    let mut polar_out = w.dense_data().unwrap().to_vec();
    polar_out.extend_from_slice(p.dense_data().unwrap());
    // The gram is Hermitian, so its exponential takes the spectral route.
    let exp_out = gram
        .exp(engine, &[0, 1], &[2, 3])
        .unwrap()
        .dense_data()
        .unwrap()
        .to_vec();
    [
        eigh_out,
        eigh_vals_out,
        svd_vals_out,
        pinv_out,
        qr_out,
        traced.dense_data().unwrap().to_vec(),
        eig_out,
        lq_out,
        qr_full_out,
        null_out,
        polar_out,
        exp_out,
    ]
}

#[test]
fn factorizations_and_trace_agree_across_widths() {
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    // Unequal blocks, small enough for the debug-build gram eigendecomposition.
    let v = space_with([5, 4, 4, 3]);
    let t = TensorMap::rand_with_seed(&mut CpuEngine::serial(), &runtime, [&v, &v], [&v], 1532)
        .unwrap();
    let serial = other_ops(&mut CpuEngine::serial(), &t);
    let wide = other_ops(&mut engine(4), &t);
    let names = [
        "eigh",
        "eigh_vals",
        "svd_vals",
        "pinv",
        "qr",
        "trace",
        "eig",
        "lq",
        "qr_full",
        "left_null",
        "left_polar",
        "exp",
    ];
    for ((name, serial), wide) in names.into_iter().zip(&serial).zip(&wide) {
        numerics::assert_slices_close(&format!("{name} width 4 vs 1"), wide, serial, 64);
    }
}

/// What: an erased engine keeps whatever auto-trait bounds its caller
/// gave it (`Send`, `Sync`, both): each such object is an execution context
/// for an operation without a lane phase (`norm`) and for one with it
/// (`permute`'s Multi recoupling), with the plain engine's results.
#[test]
fn erased_engines_with_auto_trait_bounds_are_contexts() {
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    let t = fixture(&runtime);
    let reference = &mut CpuEngine::serial();
    let want = (
        t.norm(reference, 2.0).unwrap().to_bits(),
        bits(
            t.permute(reference, &[2, 0], &[1])
                .unwrap()
                .dense_data()
                .unwrap(),
        ),
    );
    macro_rules! check {
        ($object:ty) => {{
            let mut engine = CpuEngine::serial();
            let engine: &mut $object = &mut engine;
            let got = (
                t.norm(engine, 2.0).unwrap().to_bits(),
                bits(
                    t.permute(engine, &[2, 0], &[1])
                        .unwrap()
                        .dense_data()
                        .unwrap(),
                ),
            );
            assert_eq!(got, want, stringify!($object));
        }};
    }
    check!(dyn Engine);
    check!(dyn Engine + Send);
    check!(dyn Engine + Sync);
    check!(dyn Engine + Send + Sync);
}

#[test]
fn two_engines_on_two_threads_share_one_runtime() {
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    let t = fixture(&runtime);
    let alone = workload(&mut engine(4), &t);
    let start = Barrier::new(2);
    let results: Vec<Vec<f64>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..2)
            .map(|_| {
                let start = &start;
                let t = &t;
                scope.spawn(move || {
                    let mut own = engine(4);
                    start.wait();
                    workload(&mut own, t)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for result in &results {
        assert_eq!(bits(result), bits(&alone));
    }
}

#[test]
fn a_broken_engine_is_refused_with_a_typed_error() {
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    let t = fixture(&runtime);
    for threads in [1, 4] {
        let mut engine = engine(threads);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.with_linalg_pool(|_, _| -> Result<(), _> { panic!("break the engine") })
        }));
        assert!(panicked.is_err());
        assert!(engine.is_broken());
        assert!(
            t.svd_compact(&mut engine, &[0, 1], &[2])
                .is_backend_failure(),
            "width {threads}: svd"
        );
        assert!(
            t.permute(&mut engine, &[2, 0], &[1]).is_backend_failure(),
            "width {threads}: permute"
        );
        let adjoint = t.adjoint(&mut CpuEngine::serial()).unwrap();
        assert!(
            t.compose(&mut engine, &adjoint).is_backend_failure(),
            "width {threads}: compose"
        );
        // An owned compose whose operands have no blocks runs no GEMM, and
        // its destination is all inactive: the engine is still admitted.
        let su2 = |terms: &[(usize, usize)]| {
            GradedSpace::try_new(
                Arc::new(su2_rule()),
                terms
                    .iter()
                    .map(|&(twice, degeneracy)| (su2_irrep(twice), degeneracy)),
            )
            .unwrap()
        };
        let (a, b) = (su2(&[(0, 2), (2, 3)]), su2(&[(1, 3)]));
        let good = &mut CpuEngine::serial();
        let lhs: TensorMap<_, f64> =
            TensorMap::rand_with_seed(good, &runtime, [&a], [&b], 7).unwrap();
        let rhs: TensorMap<_, f64> =
            TensorMap::rand_with_seed(good, &runtime, [&b], [&a], 8).unwrap();
        assert_eq!(lhs.subblock_count(), 0);
        assert!(
            lhs.compose(&mut engine, &rhs).is_backend_failure(),
            "width {threads}: empty-support compose"
        );
        // Host value operations whose arithmetic needs no token admit the
        // engine too: a value result, a destination write, an in-place
        // update, and the compact-diagonal arms that return before any
        // storage kernel.
        let refused = |result: Result<(), String>, what: &str| {
            let message = result.expect_err(&format!("width {threads}: {what}"));
            assert!(
                message.contains("host_region"),
                "width {threads}: {what}: {message}"
            );
        };
        let err = |e: &dyn std::fmt::Debug| format!("{e:?}");
        refused(
            t.scale(&mut engine, 2.0).map(drop).map_err(|e| err(&e)),
            "scale",
        );
        refused(
            t.norm(&mut engine, 2.0).map(drop).map_err(|e| err(&e)),
            "norm",
        );
        refused(
            t.inner(&mut engine, &t).map(drop).map_err(|e| err(&e)),
            "inner",
        );
        refused(
            t.zeros_like(&mut engine).map(drop).map_err(|e| err(&e)),
            "zeros_like",
        );
        // Short circuits that return a clone without a kernel admit it the
        // same way: identity permute, transpose, braid and repartition, and
        // an empty twist.
        refused(
            t.permute(&mut engine, &[0, 1], &[2])
                .map(drop)
                .map_err(|e| err(&e)),
            "identity permute",
        );
        refused(
            t.transpose(&mut engine, &[0, 1], &[2])
                .map(drop)
                .map_err(|e| err(&e)),
            "identity transpose",
        );
        refused(
            t.braid(&mut engine, &[0, 1], &[2], &[0, 1, 2])
                .map(drop)
                .map_err(|e| err(&e)),
            "identity braid",
        );
        refused(
            t.repartition(&mut engine, 2).map(drop).map_err(|e| err(&e)),
            "identity repartition",
        );
        refused(
            t.twist(&mut engine, &[], symtn::typed::Direction::Forward)
                .map(drop)
                .map_err(|e| err(&e)),
            "empty twist",
        );
        let mut destination = t.scale(&mut CpuEngine::serial(), 1.0).unwrap();
        let before = destination.dense_data().unwrap().to_vec();
        refused(
            t.axpby_into(&mut engine, Dest::accumulate(&mut destination))
                .map_err(|e| err(&e)),
            "axpby_into",
        );
        refused(
            destination
                .scale_in_place(&mut engine, 2.0)
                .map_err(|e| err(&e)),
            "scale_in_place",
        );
        assert_eq!(destination.dense_data().unwrap(), before.as_slice());
        let s = t
            .svd_compact(&mut CpuEngine::serial(), &[0, 1], &[2])
            .unwrap()
            .s;
        refused(
            s.norm(&mut engine, 2.0).map(drop).map_err(|e| err(&e)),
            "compact norm",
        );
        refused(
            s.scale(&mut engine, 2.0).map(drop).map_err(|e| err(&e)),
            "compact scale",
        );
        refused(
            s.axpby(&mut engine, 1.0, &s, 1.0)
                .map(drop)
                .map_err(|e| err(&e)),
            "compact axpby",
        );
    }
}

/// The physical-basis export and import admit the caller's engine like every
/// Host entry: a broken engine is the Host region's typed backend refusal,
/// reported through the conversion error.
#[test]
fn physical_conversions_refuse_a_broken_engine() {
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    let leg = GradedSpace::try_new(
        Arc::new(U1FusionRule),
        [
            (U1Irrep::new(-1).unwrap(), 2),
            (U1Irrep::new(0).unwrap(), 3),
            (U1Irrep::new(1).unwrap(), 2),
        ],
    )
    .unwrap();
    let good = &mut CpuEngine::serial();
    let t: TensorMap<_, f64> =
        TensorMap::rand_with_seed(good, &runtime, [&leg, &leg], [&leg], 5).unwrap();
    let physical = t.to_physical_dense(good).unwrap();
    let mut engine = engine(4);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.with_linalg_pool(|_, _| -> Result<(), _> { panic!("break the engine") })
    }));
    assert!(panicked.is_err() && engine.is_broken());
    let refused = |result: Result<(), symtn::typed::PhysicalDenseError<_>>| {
        matches!(
            result,
            Err(symtn::typed::PhysicalDenseError::Operation(
                symtn::typed::OperationError::Dense(symtn_dense::DenseError::Backend {
                    op: "host_region",
                    ..
                })
            ))
        )
    };
    assert!(
        refused(t.to_physical_dense(&mut engine).map(drop)),
        "export"
    );
    assert!(
        refused(t.project_physical_dense(&mut engine, &physical).map(drop)),
        "import"
    );
}

/// What: every compact (diagonal) numerical arm admits the caller's engine
/// before its spectrum arithmetic, so a broken engine is refused whatever
/// the representation: clone shortcuts, a swap read straight off the
/// spectrum, the compact adjoint, compose and contract, a compact-source
/// `permute_into` and compact `contract_into`, whose destinations keep their
/// bits. (Basis: the review probe
/// `/private/tmp/symtn-l1-rereview-probe`.)
#[test]
fn compact_arms_refuse_a_broken_engine_before_any_write() {
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    let leg =
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(0).unwrap(), 2)]).unwrap();
    let good = &mut CpuEngine::serial();
    let a = TensorMap::<_, f64>::from_subblock_fn(good, &runtime, [&leg], [&leg], |_, i| {
        (i[0] + 2 * i[1] + 1) as f64
    })
    .unwrap();
    let s = a.svd_compact(good, &[0], &[1]).unwrap().s;
    assert!(
        matches!(s.dense_data(), Err(symtn::typed::Error::Unsupported { .. })),
        "a compact diagonal stores no dense payload"
    );
    let mut destination = s.materialize(good).unwrap().zeros_like(good).unwrap();
    let before = destination.dense_data().unwrap().to_vec();

    let mut engine = CpuEngine::serial();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.with_linalg_pool(|_, _| -> Result<(), _> { panic!("break the engine") })
    }));
    assert!(panicked.is_err() && engine.is_broken());
    let engine = &mut engine;
    let spec = ContractSpec {
        lhs: &[1],
        rhs: &[0],
        codomain: &[0],
        domain: &[1],
    };
    assert!(
        s.permute(engine, &[0], &[1]).is_backend_failure(),
        "identity permute"
    );
    assert!(s.permute(engine, &[1], &[0]).is_backend_failure(), "swap");
    assert!(
        s.twist(engine, &[], Direction::Forward)
            .is_backend_failure(),
        "empty twist"
    );
    assert!(s.adjoint(engine).is_backend_failure(), "compact adjoint");
    assert!(
        s.compose(engine, &s).is_backend_failure(),
        "compact compose"
    );
    assert!(
        s.contract(engine, &s, &spec).is_backend_failure(),
        "compact contract"
    );
    assert!(s
        .permute_into(engine, &[0], &[1], Dest::overwrite(&mut destination))
        .is_backend_failure());
    assert_eq!(destination.dense_data().unwrap(), before.as_slice());
    // Compact `contract_into` (diagonal·diagonal, diagonal·dense,
    // dense·diagonal), with and without a zero alpha: the nonzero diagonal
    // of the destination shows any write, the `β = 0` overwrite included.
    let mut target = s.materialize(good).unwrap();
    let target_before = target.dense_data().unwrap().to_vec();
    for (lhs, rhs, what) in [(&s, &s, "D·D"), (&s, &a, "D·t"), (&a, &s, "t·D")] {
        for alpha in [1.0, 0.0] {
            assert!(
                lhs.contract_into(engine, rhs, &spec, Dest::scaled(&mut target, alpha, 0.0))
                    .is_backend_failure(),
                "compact contract_into {what}, alpha {alpha}"
            );
            assert_eq!(target.dense_data().unwrap(), target_before.as_slice());
        }
    }
    // A dense lazy adjoint moves no payload and needs nothing of the engine.
    assert!(a.adjoint(engine).is_ok());
}

/// A prepared composition whose operands have no blocks runs no GEMM, and
/// `Dest::accumulate` keeps every (inactive) destination block, so nothing
/// opens an execution section; the engine is still admitted, as the eager
/// composition does, and a broken one is refused before any write.
#[test]
fn prepared_empty_product_accumulate_refuses_a_broken_engine() {
    let _serial = crate::counting_alloc::serial();
    let runtime = Runtime::new();
    let good = &mut CpuEngine::serial();
    let u1 = |charge| {
        GradedSpace::try_new(Arc::new(U1FusionRule), [(U1Irrep::new(charge).unwrap(), 2)]).unwrap()
    };
    let (q0, q1) = (u1(0), u1(1));
    let a: TensorMap<_, f64> = TensorMap::rand_with_seed(good, &runtime, [&q0], [&q1], 7).unwrap();
    let b: TensorMap<_, f64> = TensorMap::rand_with_seed(good, &runtime, [&q1], [&q0], 8).unwrap();
    assert_eq!((a.subblock_count(), b.subblock_count()), (0, 0));
    let lhs = symtn::typed::StackedTensorMap::pack(&[&a, &a]).unwrap();
    let rhs = symtn::typed::StackedTensorMap::pack(&[&b, &b]).unwrap();
    let plan = symtn::typed::ComposePlan::new(good, &lhs, &rhs).unwrap();
    let mut workspace = plan.workspace().unwrap();
    let member = TensorMap::<_, f64>::rand_with_seed(good, &runtime, [&q0], [&q0], 9).unwrap();
    let mut dst = symtn::typed::StackedTensorMap::pack(&[&member, &member]).unwrap();
    let before = member.dense_data().unwrap().to_vec();
    assert!(!before.is_empty());
    for threads in [1, 4] {
        let mut engine = engine(threads);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            engine.with_linalg_pool(|_, _| -> Result<(), _> { panic!("break the engine") })
        }));
        assert!(panicked.is_err() && engine.is_broken());
        assert!(
            plan.execute_into(
                &mut engine,
                &lhs,
                &rhs,
                Dest::accumulate(&mut dst),
                &mut workspace
            )
            .is_backend_failure(),
            "width {threads}"
        );
        for i in 0..2 {
            assert_eq!(dst.member(good, i).unwrap().dense_data().unwrap(), before);
        }
    }
    plan.execute_into(good, &lhs, &rhs, Dest::accumulate(&mut dst), &mut workspace)
        .unwrap();
}
