//! `TensorMap::restrict_leg` and `embed_leg` on a real device.
//!
//! The Host operations are checked against dense expansion in
//! `restrict_embed_leg.rs`. Here the device result must equal the Host result
//! of the same payload (values are moved, not recomputed) and nothing may be
//! downloaded. `cuda_transfer_stats` is thread-local.

use num_complex::Complex64;

use symtn::expert::cuda_transfer_stats;
use symtn::typed::{CpuEngine, GradedSpace, LegSelection, Runtime};

use crate::stacked_fixtures as fixtures;

/// The kept-position shapes of a restriction on `parent`: a prefix of every
/// sector, then [`fixtures::selections`] (a suffix with some sectors
/// dropped, one index of the last sector with every other sector dropped,
/// and two runs per sector of degeneracy at least three), then every sector
/// dropped (an empty payload: no blocks, no moves).
fn kinds<R>(parent: &GradedSpace<R>) -> Vec<LegSelection<R>>
where
    R: symtn::sector::TypedSectorAdmission,
    R::Mode: symtn::typed::TypedTensorModeDispatch<R> + symtn::typed::TypedTruncationDispatch<R>,
{
    let prefix = LegSelection::try_new(
        parent,
        parent
            .sectors()
            .unwrap()
            .iter()
            .zip(parent.degeneracies())
            .map(|(sector, &degeneracy)| (sector.clone(), 0..degeneracy.max(2) - 1)),
    )
    .unwrap();
    let mut kinds = vec![prefix];
    kinds.extend(fixtures::selections(parent));
    // `try_new` refuses an empty selection; `Rank(0)` keeps nothing.
    let ones: Vec<_> = parent
        .sectors()
        .unwrap()
        .into_iter()
        .zip(parent.degeneracies())
        .map(|(sector, &degeneracy)| symtn::typed::SectorSpectrum {
            sector,
            values: vec![1.0; degeneracy],
        })
        .collect();
    let nothing = parent.find_truncated(&ones, &symtn::typed::Truncation::rank(0));
    kinds.push(nothing.unwrap().selection);
    kinds
}

/// Equal bits, except that `-0` and `+0` are one class: the Host embedding
/// adds the source into a zero output (`0 + (-0) = +0`), while the device
/// moves the source bits.
fn assert_equal_up_to_zero_sign<D: fixtures::Payload>(left: &[D], right: &[D], label: &str) {
    let unsigned = |part: u64| if part == 1 << 63 { 0 } else { part };
    assert_eq!(left.len(), right.len(), "{label}: length");
    for (index, (&l, &r)) in left.iter().zip(right).enumerate() {
        let (l, r) = (l.bits(), r.bits());
        assert_eq!(
            (unsigned(l.0), unsigned(l.1)),
            (unsigned(r.0), unsigned(r.1)),
            "{label}: entry {index}"
        );
    }
}

/// Runs `$body` for `[a, a*] <- [a, a*]` of `f64` and `Complex64`, binding
/// the Host tensor, its device copy and the four legs' parents.
macro_rules! per_dtype {
    ($cuda:ident, $engine:ident, $label:expr, $leg:expr, |$host:ident, $device:ident, $parents:ident, $name:ident| $body:block) => {{
        let leg = $leg;
        let a = leg(0);
        let dual = a.dual().unwrap();
        let runtime = Runtime::new();
        per_dtype!(@dtype $cuda, $engine, $label, &runtime, &a, &dual, f64, |$host, $device, $parents, $name| $body);
        per_dtype!(@dtype $cuda, $engine, $label, &runtime, &a, &dual, Complex64, |$host, $device, $parents, $name| $body);
    }};
    (@dtype $cuda:ident, $engine:ident, $label:expr, $runtime:expr, $a:expr, $dual:expr, $d:ty, |$host:ident, $device:ident, $parents:ident, $name:ident| $body:block) => {{
        // Why a closure: each expansion becomes its own stack frame, so the
        // symmetries times dtypes do not overflow a debug test thread.
        let mut check = || {
            let $host = mixed_members!($engine, $runtime, $a, $dual, $d, 1).pop().unwrap();
            let $device = $host.place($cuda).unwrap();
            let $parents = [$a, $dual, $a, $dual];
            let $name = format!("{} {}", $label, stringify!($d));
            $body
        };
        check();
    }};
}

macro_rules! restrict_matches_host {
    ($cuda:ident, $engine:ident, $label:expr, $leg:expr) => {
        per_dtype!(
            $cuda,
            $engine,
            $label,
            $leg,
            |host, device, parents, name| {
                let mut sets: Vec<Vec<(usize, LegSelection<_>)>> = Vec::new();
                for (axis, parent) in parents.iter().enumerate() {
                    sets.extend(kinds(parent).into_iter().map(|kind| vec![(axis, kind)]));
                }
                // A codomain and a domain leg at once, two runs and one index.
                sets.push(vec![
                    (0, kinds(parents[0])[3].clone()),
                    (3, kinds(parents[3])[2].clone()),
                ]);
                for (choice, set) in sets.iter().enumerate() {
                    let set: Vec<_> = set.iter().map(|(axis, kind)| (*axis, kind)).collect();
                    let label = format!("{name} set {choice}");
                    let expected = host.restrict_leg($engine, &set).unwrap();
                    let actual = device
                        .restrict_leg($cuda, &set)
                        .unwrap()
                        .place(&mut CpuEngine::serial())
                        .unwrap();
                    assert!(
                        actual.structure_signature() == expected.structure_signature(),
                        "{label}: space"
                    );
                    fixtures::assert_bit_exact(
                        actual.dense_data().unwrap(),
                        expected.dense_data().unwrap(),
                        &label,
                    );
                }
            }
        )
    };
}

/// Device `restrict_leg` equals Host `restrict_leg` bit for bit, for U(1),
/// SU(2) and fermionic sectors, real and complex payloads, a prefix, a
/// suffix, one index (every other sector dropped) and a two-run selection,
/// on each codomain and domain leg (dual and not) and on a two-leg set.
#[test]
#[ignore = "requires a CUDA device"]
fn device_restrict_matches_host() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for_each_symmetry!(engine, restrict_matches_host, cuda);
}

macro_rules! embed_round_trip {
    ($cuda:ident, $engine:ident, $label:expr, $leg:expr) => {
        per_dtype!(
            $cuda,
            $engine,
            $label,
            $leg,
            |host, device, parents, name| {
                for (axis, parent) in parents.iter().enumerate() {
                    for (choice, kind) in kinds(parent).iter().enumerate() {
                        let label = format!("{name} axis {axis} selection {choice}");
                        let restricted = device.restrict_leg($cuda, &[(axis, kind)]).unwrap();
                        let embedded = restricted.embed_leg($cuda, axis, kind).unwrap();
                        let back = embedded.restrict_leg($cuda, &[(axis, kind)]).unwrap();
                        fixtures::assert_bit_exact(
                            back.place(&mut CpuEngine::serial())
                                .unwrap()
                                .dense_data()
                                .unwrap(),
                            restricted
                                .place(&mut CpuEngine::serial())
                                .unwrap()
                                .dense_data()
                                .unwrap(),
                            &format!("{label}: restrict after embed"),
                        );
                        let projected = host
                            .restrict_leg($engine, &[(axis, kind)])
                            .unwrap()
                            .embed_leg($engine, axis, kind)
                            .unwrap();
                        let embedded = embedded.place(&mut CpuEngine::serial()).unwrap();
                        assert!(
                            embedded.structure_signature() == projected.structure_signature(),
                            "{label}: space"
                        );
                        assert_equal_up_to_zero_sign(
                            embedded.dense_data().unwrap(),
                            projected.dense_data().unwrap(),
                            &format!("{label}: embed after restrict"),
                        );
                    }
                }
            }
        )
    };
}

/// Device `embed_leg` inverts device `restrict_leg` (bit for bit), and
/// embedding a restriction is the Host projector, over the same matrix as
/// [`device_restrict_matches_host`].
#[test]
#[ignore = "requires a CUDA device"]
fn device_embed_round_trip() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    for_each_symmetry!(engine, embed_round_trip, cuda);
}

/// The U(1) fixture of the matrices above, real payload.
fn u1_fixture(
    engine: &mut CpuEngine,
    runtime: &Runtime,
) -> (
    symtn::typed::TensorMap<fixtures::U1FusionRule, f64>,
    GradedSpace<fixtures::U1FusionRule>,
) {
    let q = |charge| fixtures::U1Irrep::new(charge).unwrap();
    let a = GradedSpace::try_new(
        std::sync::Arc::new(fixtures::U1FusionRule),
        [(q(-1), 2), (q(0), 1), (q(1), 3)],
    )
    .unwrap();
    let dual = a.dual().unwrap();
    let tensor = mixed_members!(engine, runtime, &a, &dual, f64, 1)
        .pop()
        .unwrap();
    (tensor, a)
}

/// Neither device operation transfers anything to the Host.
#[test]
#[ignore = "requires a CUDA device"]
fn device_restrict_downloads_nothing() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let (host, a) = u1_fixture(engine, &runtime);
    let device = host.place(cuda).unwrap();
    let kind = &kinds(&a)[3];

    let before = cuda_transfer_stats();
    let restricted = device.restrict_leg(cuda, &[(0, kind)]).unwrap();
    let embedded = restricted.embed_leg(cuda, 0, kind).unwrap();
    let after = cuda_transfer_stats();
    assert_eq!(
        (
            after.d2h_calls - before.d2h_calls,
            after.d2h_bytes - before.d2h_bytes
        ),
        (0, 0)
    );
    drop(embedded);
}

/// Structural rejections are the Host's, and a lazy adjoint device operand
/// is `UnsupportedOnDevice`.
#[test]
#[ignore = "requires a CUDA device"]
fn device_restrict_rejects_like_host() {
    let engine = &mut CpuEngine::serial();
    let cuda = &mut crate::common::cuda_engine();
    let runtime = Runtime::new();
    let (host, a) = u1_fixture(engine, &runtime);
    let device = host.place(cuda).unwrap();
    let on_a = &kinds(&a)[0];
    let on_dual = &kinds(&a.dual().unwrap())[0];

    let sets: [Vec<(usize, &LegSelection<_>)>; 4] = [
        vec![],
        vec![(0, on_a), (0, on_a)],
        vec![(1, on_a)],
        vec![(4, on_a)],
    ];
    for set in &sets {
        let expected = host.restrict_leg(engine, set).err().unwrap();
        let actual = device.restrict_leg(cuda, set).err().unwrap();
        assert_eq!(
            format!("{actual:?}"),
            format!("{expected:?}"),
            "set {set:?}"
        );
    }
    let restricted = device.restrict_leg(cuda, &[(0, on_a)]).unwrap();
    let expected = host
        .restrict_leg(engine, &[(0, on_a)])
        .unwrap()
        .embed_leg(engine, 1, on_dual)
        .err()
        .unwrap();
    let actual = restricted.embed_leg(cuda, 1, on_dual).err().unwrap();
    assert_eq!(format!("{actual:?}"), format!("{expected:?}"), "embed axis");

    let lazy = device.adjoint(cuda).unwrap();
    assert!(matches!(
        lazy.restrict_leg(cuda, &[(0, on_a)]),
        Err(symtn::typed::Error::UnsupportedOnDevice(_))
    ));
    // The adjoint moves the restricted domain leg 2 to codomain leg 0.
    let lazy = device
        .restrict_leg(cuda, &[(2, on_a)])
        .unwrap()
        .adjoint(cuda)
        .unwrap();
    assert!(matches!(
        lazy.embed_leg(cuda, 0, on_a),
        Err(symtn::typed::Error::UnsupportedOnDevice(_))
    ));
}
