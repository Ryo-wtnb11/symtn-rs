//! Admitting the caller's engine takes no execution resource from it: a Host
//! operation that decides no width and runs no parallel section, or whose
//! kernels cannot fork, creates no ledger root on a team-backed engine,
//! while an operation that forks on the same engine creates its one root,
//! which the dependency kernels it calls share, and a stage with nothing to
//! do adds none. A vector operation decides its width before any token
//! exists: it forks on one root when its payload pays for a section, and
//! otherwise takes none.
//!
//! Each test settles the engine's movement calibration with a permute before
//! it counts roots: an unsettled `Auto` movement region calibrates again, and
//! its dispatch probes fork on that region's root, so they could stand in
//! for an operation's own fork or give a root to an operation that takes
//! none.

#![cfg(feature = "ledger-roots")]

use num_complex::Complex64;
use symtn::sector::{charge, U1};
use symtn::{ContractSpec, CpuEngine, Dest, GradedSpace, LegSelection, StackedTensor, Tensor};
use symtn_operations::host_pool::{eager_test_engine, test_engine};
use symtn_operations::settle_movement_calibration;
use tenferro_cpu::threadteam::ledger;
use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy};

use crate::common::COMPOSE;
use crate::legs::u1_leg;

const THREADS: usize = 4;

fn leg() -> GradedSpace<U1> {
    u1_leg(&[(-1, 5), (0, 6), (1, 4)])
}

/// A team-backed engine of `THREADS` workers whose cost rule admits every
/// parallel section, so the forking control cannot fall back to serial.
fn team_engine() -> CpuEngine {
    let engine = eager_test_engine(THREADS);
    assert!(engine.has_team(), "the engine holds a reserved team");
    assert_eq!(engine.num_threads(), THREADS);
    engine
}

/// The ledger roots `op` creates on `engine`, setup roots drained first.
fn roots_of<R>(engine: &mut CpuEngine, op: impl FnOnce(&mut CpuEngine) -> R) -> Vec<u64> {
    engine.take_ledger_roots();
    op(engine);
    engine.take_ledger_roots()
}

/// Calls of an operation over which [`forks_on_one_root`] looks for a fork.
const ROUNDS: usize = 8;

/// Whether `op` forks: every call creates exactly one root on `engine`, and
/// in one of [`ROUNDS`] calls two of that root's tasks are live at once.
///
/// Why several calls: `max_live > 1` needs a member's task to overlap
/// another's, and a member a busy or oversubscribed host (more participants
/// than CPUs, whose members park at once) schedules late finds a short
/// operation's other tasks already done. An operation that never forks
/// fails every call.
fn forks_on_one_root<R>(
    engine: &mut CpuEngine,
    what: &str,
    mut op: impl FnMut(&mut CpuEngine) -> R,
) -> bool {
    (0..ROUNDS).any(|_| {
        let roots = roots_of(engine, &mut op);
        assert_eq!(roots.len(), 1, "{what}: one root");
        ledger::max_live(roots[0]) > 1
    })
}

macro_rules! no_decision_ops_create_no_root {
    ($name:ident, $d:ty) => {
        #[test]
        fn $name() {
            let v = leg();
            let setup = &mut CpuEngine::serial();
            let x: Tensor<U1, $d> = Tensor::rand_with_seed(setup, [&v, &v], [&v], 11).unwrap();
            let physical = x.to_array(setup).unwrap();
            assert!(x.subblock_count() > 1, "a multi-block fixture");

            let mut engine = team_engine();
            settle_movement_calibration(&mut engine, |e| {
                x.permute(e, &[2, 0], &[1]).unwrap();
            });
            let cases: [(&str, Vec<u64>); 2] = [
                (
                    "to_array",
                    roots_of(&mut engine, |e| x.to_array(e).unwrap()),
                ),
                (
                    "from_array",
                    roots_of(&mut engine, |e| {
                        Tensor::from_array(e, [&v, &v], [&v], &physical.data).unwrap()
                    }),
                ),
            ];
            let minted: Vec<_> = cases
                .iter()
                .filter(|(_, roots)| !roots.is_empty())
                .map(|(what, roots)| (*what, roots.len()))
                .collect();
            assert!(minted.is_empty(), "roots per operation: {minted:?}");

            // Why the control: zero roots on an engine that never forks would
            // prove nothing. A nonidentity permute replays its blocks across
            // the team on this same engine.
            //
            // Why `Outer`: under `Auto` the replay prices its lane width with
            // the dispatch the engine's movement calibration measured, so a
            // loaded host keeps this small replay serial. A forced policy
            // takes `min(budget, lanes)` without the model.
            engine.set_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Outer));
            assert!(
                forks_on_one_root(&mut engine, "permute", |e| {
                    x.permute(e, &[2, 0], &[1]).unwrap()
                }),
                "the permute forks"
            );
        }
    };
}

no_decision_ops_create_no_root!(no_decision_ops_create_no_root_f64, f64);
no_decision_ops_create_no_root!(no_decision_ops_create_no_root_c64, Complex64);

/// A team engine of `THREADS` workers whose one-second dispatch cost no
/// test payload pays for.
fn never_paying_engine() -> CpuEngine {
    use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
    let row = WidthCosts::flat(std::time::Duration::from_secs(1));
    let engine = CpuEngine::new(
        tenferro_cpu::Pool::builder()
            .threads(THREADS)
            .dispatch_costs(DispatchCosts::new(row, row, row))
            .build()
            .expect("test pool"),
    );
    assert!(engine.has_team(), "the engine holds a reserved team");
    engine
}

macro_rules! vector_ops_fork_on_one_root_or_mint_none {
    ($name:ident, $d:ty) => {
        #[test]
        fn $name() {
            let v = leg();
            let setup = &mut CpuEngine::serial();
            let x: Tensor<U1, $d> = Tensor::rand_with_seed(setup, [&v, &v], [&v], 51).unwrap();
            let mut y = Tensor::rand_with_seed(setup, [&v, &v], [&v], 52).unwrap();
            let mut xa_dst: Tensor<U1, $d> =
                Tensor::rand_with_seed(setup, [&v], [&v, &v], 53).unwrap();
            let (one, half, zero) = (<$d>::from(1.0), <$d>::from(0.5), <$d>::from(0.0));

            let mut run = |engine: &mut CpuEngine| -> Vec<(&'static str, Vec<u64>)> {
                vec![
                    (
                        "axpby_into",
                        roots_of(engine, |e| {
                            x.axpby_into(e, Dest::scaled(&mut y, half, one)).unwrap()
                        }),
                    ),
                    (
                        "copy",
                        roots_of(engine, |e| {
                            x.axpby_into(e, Dest::scaled(&mut y, one, zero)).unwrap()
                        }),
                    ),
                    ("inner", roots_of(engine, |e| x.inner(e, &y).unwrap())),
                    ("norm", roots_of(engine, |e| x.norm(e).unwrap())),
                    (
                        "norm inf",
                        roots_of(engine, |e| x.norm_with(e, f64::INFINITY).unwrap()),
                    ),
                    (
                        "scale_in_place",
                        roots_of(engine, |e| y.scale_in_place(e, half).unwrap()),
                    ),
                    ("scale", roots_of(engine, |e| x.scale(e, half).unwrap())),
                    (
                        "axpby",
                        roots_of(engine, |e| x.axpby(e, half, &y, one).unwrap()),
                    ),
                ]
            };
            // `ROUNDS` rounds for the reason `forks_on_one_root` gives; one
            // round runs every operation, as the engines below do.
            let mut team = team_engine();
            let mut forked = std::collections::BTreeSet::new();
            let mut unforked = Vec::new();
            for _ in 0..ROUNDS {
                unforked.clear();
                for (what, roots) in run(&mut team) {
                    assert_eq!(roots.len(), 1, "{what}: one root on the zero-cost engine");
                    if ledger::max_live(roots[0]) > 1 {
                        forked.insert(what);
                    }
                    if !forked.contains(what) {
                        unforked.push(what);
                    }
                }
                if unforked.is_empty() {
                    break;
                }
            }
            assert!(unforked.is_empty(), "never forked: {unforked:?}");
            drop(team);
            let mut never_paying = never_paying_engine();
            for (kind, engine) in [
                ("never-paying", &mut never_paying),
                ("serial", &mut CpuEngine::serial()),
            ] {
                let cases = run(engine);
                let minted: Vec<_> = cases
                    .iter()
                    .filter(|(_, roots)| !roots.is_empty())
                    .map(|(what, roots)| (*what, roots.len()))
                    .collect();
                assert!(minted.is_empty(), "{kind}: roots per operation: {minted:?}");
            }
            // The lazy plain copy is not gated: its copy plan prices its own
            // runs, so it takes its token whatever the engine's costs.
            let lazy_copy = roots_of(&mut never_paying, |e| {
                let xa = x.adjoint(e).unwrap();
                xa.axpby_into(e, Dest::scaled(&mut xa_dst, one, zero))
                    .unwrap()
            });
            assert_eq!(lazy_copy.len(), 1, "adjoint copy: one root at any cost");
        }
    };
}

vector_ops_fork_on_one_root_or_mint_none!(vector_ops_fork_on_one_root_or_mint_none_f64, f64);
vector_ops_fork_on_one_root_or_mint_none!(vector_ops_fork_on_one_root_or_mint_none_c64, Complex64);

// Why one root at either beta: every destination block of a block-diagonal
// product is written by a GEMM, so neither beta leaves an inactive block to
// initialize, and the GEMMs' dependency calls run on the root they forked.
#[test]
fn forking_contraction_creates_one_root() {
    let v = u1_leg(&[(-1, 40), (0, 48), (1, 32)]);
    let setup = &mut CpuEngine::serial();
    let x: Tensor<U1, f64> = Tensor::rand_with_seed(setup, [&v], [&v], 21).unwrap();
    let y = Tensor::rand_with_seed(setup, [&v], [&v], 22).unwrap();
    let mut out = x.compose(setup, &y).unwrap();
    assert!(out.subblock_count() > 1, "a multi-block product");

    let mut engine = team_engine();
    settle_movement_calibration(&mut engine, |e| {
        x.permute(e, &[1], &[0]).unwrap();
    });
    for beta in [0.0, 1.0] {
        assert!(
            forks_on_one_root(&mut engine, "planar_contract_into", |e| {
                x.planar_contract_into(e, &y, COMPOSE, Dest::scaled(&mut out, 1.0, beta))
                    .unwrap()
            }),
            "the GEMMs fork at beta = {beta}"
        );
    }
}

/// `[v] <- [v]` contracted over `[w]`, which shares no sector with `v`: every
/// destination block is inactive, so the contraction runs no GEMM and only
/// initializes the destination.
fn unreachable_bond() -> (GradedSpace<U1>, GradedSpace<U1>) {
    (u1_leg(&[(-1, 5), (1, 4)]), u1_leg(&[(0, 3)]))
}

/// The inactive ranges of a contraction destination are filled or scaled on
/// one root of a team whose costs admit it, before the GEMMs take theirs,
/// with the values the calling thread writes: `beta = 0` of either sign
/// gives +0.0 whatever the destination held, any other `beta` multiplies.
///
/// Why a bond of charge -1: the coupled sectors are stored in the order 0, -1,
/// 1, so one inactive range starts at 0 and the other past the GEMM's block,
/// and each must be written at its own offset.
#[test]
fn inactive_ranges_around_a_product_fork_on_one_root_with_the_serial_values() {
    let v = u1_leg(&[(-1, 5), (0, 6), (1, 4)]);
    let bond = u1_leg(&[(-1, 3)]);
    let setup = &mut CpuEngine::serial();
    let lhs: Tensor<U1, f64> = Tensor::rand_with_seed(setup, [&v], [&bond], 41).unwrap();
    let rhs: Tensor<U1, f64> = Tensor::rand_with_seed(setup, [&bond], [&v], 42).unwrap();
    let mut engine = team_engine();
    settle_movement_calibration(&mut engine, |e| {
        lhs.permute(e, &[1], &[0]).unwrap();
    });
    for (beta, held, inactive) in [
        (0.0, f64::NAN, 0.0f64),
        (-0.0, f64::INFINITY, 0.0),
        (0.5, -3.0, -1.5),
    ] {
        let contracted = |engine: &mut CpuEngine| {
            let mut out: Tensor<U1, f64> =
                Tensor::from_subblock_fn(&mut CpuEngine::serial(), [&v], [&v], |_, _| held)
                    .unwrap();
            let roots = roots_of(engine, |e| {
                lhs.planar_contract_into(e, &rhs, COMPOSE, Dest::scaled(&mut out, 1.0, beta))
                    .unwrap()
            });
            (out.dense_data().unwrap().to_vec(), roots)
        };
        let (want, _) = contracted(setup);
        assert_eq!(want.len(), 36 + 25 + 16);
        let fill_forks = (0..ROUNDS).any(|_| {
            let (data, roots) = contracted(&mut engine);
            for range in [0..36, 61..77] {
                for values in [&want[range.clone()], &data[range]] {
                    assert!(
                        values.iter().all(|x| x.to_bits() == inactive.to_bits()),
                        "beta = {beta:?}: {values:?}"
                    );
                }
            }
            crate::numerics::assert_slices_close("product", &data[36..61], &want[36..61], 16);
            assert_eq!(roots.len(), 2, "beta = {beta:?}: the fill, then the GEMMs");
            ledger::max_live(roots[0]) > 1
        });
        assert!(fill_forks, "beta = {beta:?}: a range is split");
    }
}

/// The inactive ranges of the core scratch are filled on the calling thread
/// by the call that allocates it, and on one more root by a call that finds
/// it kept.
///
/// Why a call on another engine first: it warms the structure caches, so no
/// compilation adds a root to the first call of the engine under test, which
/// has no core scratch yet.
#[test]
fn only_kept_core_scratch_is_filled_on_a_root() {
    let v = leg();
    let bond = u1_leg(&[(0, 3)]);
    let setup = &mut CpuEngine::serial();
    let lhs: Tensor<U1, f64> = Tensor::rand_with_seed(setup, [&v, &v], [&bond], 43).unwrap();
    let rhs: Tensor<U1, f64> = Tensor::rand_with_seed(setup, [&bond], [&v, &v], 44).unwrap();
    // The output legs mix both operands' open legs, so no source order avoids
    // the output transform and its core scratch.
    let contract = |e: &mut CpuEngine| {
        lhs.contract(e, &rhs, ContractSpec::new(&[2], &[0], &[0, 2], &[1, 3]))
            .unwrap()
    };
    let want = contract(setup);
    let mut engine = team_engine();
    settle_movement_calibration(&mut engine, |e| {
        lhs.permute(e, &[1], &[0, 2]).unwrap();
    });
    let roots: [usize; 3] = std::array::from_fn(|_| {
        roots_of(&mut engine, |e| {
            let got = contract(e);
            crate::numerics::assert_slices_close(
                "contraction",
                got.dense_data().unwrap(),
                want.dense_data().unwrap(),
                16,
            );
        })
        .len()
    });
    assert_eq!(roots, [roots[0], roots[0] + 1, roots[0] + 1]);
}

macro_rules! non_forking_ops_create_no_root {
    ($name:ident, $d:ty) => {
        // Why each case cannot fork: a `beta = 1` scatter, the inactive-block
        // fill or scale of a stacked replay without a product, a Sequential
        // replay at width one, and every axpby or trace action but a plain
        // copy run on the calling thread. Both a real-cost and a zero-cost
        // engine must take no token for them. On the real-cost engine the
        // inactive range of a one-member contraction is too short to pay for
        // a section (`inactive_ranges_around_a_product_fork_on_one_root_with_the_serial_values`
        // is the zero-cost control), and a permute of a one-block tensor (one
        // destination run of 8 elements), accumulating or overwriting, has
        // no split to choose and a role too small to pay for a plan's
        // fan-out, so it takes none either; a larger one on the zero-cost
        // engine forks (the control in `no_decision_ops_create_no_root`).
        //
        // Why one run: whether a tensor of several runs splits compares the
        // calibration's measured dispatch with the modeled saving, and for a
        // tiny tensor the two are of the same size (five runs of 12, 2, 2, 2
        // and 2 elements save about 0.9 us, against a measured two-way
        // dispatch of 0.9 to 1.8 us), so the outcome would follow the host's
        // timing. The split decision itself is tested with explicit
        // constants in symtn-operations.
        #[test]
        fn $name() {
            let v = leg();
            let setup = &mut CpuEngine::serial();
            let x: Tensor<U1, $d> = Tensor::rand_with_seed(setup, [&v, &v], [&v], 31).unwrap();
            let mut xa_dst: Tensor<U1, $d> =
                Tensor::rand_with_seed(setup, [&v], [&v, &v], 32).unwrap();
            let square: Tensor<U1, $d> =
                Tensor::rand_with_seed(setup, [&v, &v], [&v, &v], 33).unwrap();
            let pairs = [(0, 2)];
            let mut traced = square.trace_pairs(setup, &pairs).unwrap();
            let selection = LegSelection::new(&v, [(charge(0), 1..4), (charge(1), 0..2)]).unwrap();
            let restricted = x.restrict_leg(setup, &[(1, &selection)]).unwrap();
            let tiny_leg = u1_leg(&[(0, 2)]);
            let tiny: Tensor<U1, $d> =
                Tensor::rand_with_seed(setup, [&tiny_leg, &tiny_leg], [&tiny_leg], 36).unwrap();
            let mut permuted = tiny.permute(setup, &[2, 0], &[1]).unwrap();

            let (open, bond) = unreachable_bond();
            let lhs: Tensor<U1, $d> = Tensor::rand_with_seed(setup, [&open], [&bond], 34).unwrap();
            let rhs: Tensor<U1, $d> = Tensor::rand_with_seed(setup, [&bond], [&open], 35).unwrap();
            let mut out = lhs.compose(setup, &rhs).unwrap();
            assert!(
                out.subblock_count() > 1,
                "a multi-block inactive destination"
            );
            let stacked = |t: &Tensor<U1, $d>| StackedTensor::pack(&[t, t]).unwrap();
            let (left, right) = (stacked(&lhs), stacked(&rhs));
            let mut stacked_out = stacked(&out);

            let one = <$d>::from(1.0);
            let half = <$d>::from(0.5);
            let zero = <$d>::from(0.0);
            for (kind, mut engine) in [
                ("zero-cost", team_engine()),
                ("real-cost", test_engine(THREADS)),
            ] {
                assert!(
                    engine.has_team(),
                    "{kind}: the engine holds a reserved team"
                );
                settle_movement_calibration(&mut engine, |e| {
                    x.permute(e, &[2, 0], &[1]).unwrap();
                });
                let mut cases = vec![
                    (
                        "embed_leg",
                        roots_of(&mut engine, |e| {
                            restricted.embed_leg(e, &[(1, &selection)]).unwrap()
                        }),
                    ),
                    (
                        "adjoint axpby",
                        roots_of(&mut engine, |e| {
                            let xa = x.adjoint(e).unwrap();
                            xa.axpby_into(e, Dest::scaled(&mut xa_dst, one, half))
                                .unwrap()
                        }),
                    ),
                    (
                        "trace_pairs_into",
                        roots_of(&mut engine, |e| {
                            square
                                .trace_pairs_into(e, &pairs, Dest::scaled(&mut traced, one, half))
                                .unwrap()
                        }),
                    ),
                ];
                if kind == "real-cost" {
                    cases.push((
                        "accumulating permute_into",
                        roots_of(&mut engine, |e| {
                            tiny.permute_into(
                                e,
                                &[2, 0],
                                &[1],
                                Dest::scaled(&mut permuted, one, half),
                            )
                            .unwrap()
                        }),
                    ));
                    cases.push((
                        "permute",
                        roots_of(&mut engine, |e| tiny.permute(e, &[2, 0], &[1]).unwrap()),
                    ));
                }
                for beta in [zero, half] {
                    if kind == "real-cost" {
                        cases.push((
                            "inactive contraction",
                            roots_of(&mut engine, |e| {
                                lhs.planar_contract_into(
                                    e,
                                    &rhs,
                                    COMPOSE,
                                    Dest::scaled(&mut out, one, beta),
                                )
                                .unwrap()
                            }),
                        ));
                    }
                    cases.push((
                        "inactive stacked contraction",
                        roots_of(&mut engine, |e| {
                            left.contract_into(
                                e,
                                &right,
                                COMPOSE,
                                Dest::scaled(&mut stacked_out, one, beta),
                            )
                            .unwrap()
                        }),
                    ));
                }
                let auto =
                    engine.set_batch_policy(CpuBatchPolicy::new(CpuBatchStrategy::Sequential));
                cases.push((
                    "Sequential permute",
                    roots_of(&mut engine, |e| x.permute(e, &[2, 0], &[1]).unwrap()),
                ));
                engine.set_batch_policy(auto);
                let minted: Vec<_> = cases
                    .iter()
                    .filter(|(_, roots)| !roots.is_empty())
                    .map(|(what, roots)| (*what, roots.len()))
                    .collect();
                assert!(minted.is_empty(), "{kind}: roots per operation: {minted:?}");
            }
        }
    };
}

non_forking_ops_create_no_root!(non_forking_ops_create_no_root_f64, f64);
non_forking_ops_create_no_root!(non_forking_ops_create_no_root_c64, Complex64);

// Why these two still take a token: a plain copy (`alpha = 1, beta = 0`)
// runs Strided's copy plan, which forks whenever its estimate pays the
// team's dispatch cost. On the zero-cost engine that is every nonempty
// block (`estimate >= PAYS * 0`), and the widest width wins, so each
// operation must create its one root and fork on it.
#[test]
fn plain_copy_actions_take_one_forking_root() {
    let v = u1_leg(&[(-1, 40), (0, 48), (1, 32)]);
    let w = u1_leg(&[(0, 2)]);
    let setup = &mut CpuEngine::serial();
    let x: Tensor<U1, f64> = Tensor::rand_with_seed(setup, [&v], [&v], 41).unwrap();
    let mut x_dst = Tensor::rand_with_seed(setup, [&v], [&v], 42).unwrap();
    let square: Tensor<U1, f64> = Tensor::rand_with_seed(setup, [&v, &w], [&v, &w], 43).unwrap();
    let pairs = [(1, 3)];
    let mut traced = square.trace_pairs(setup, &pairs).unwrap();

    let mut engine = team_engine();
    settle_movement_calibration(&mut engine, |e| {
        x.permute(e, &[1], &[0]).unwrap();
    });
    assert!(
        forks_on_one_root(&mut engine, "adjoint copy", |e| {
            let xa = x.adjoint(e).unwrap();
            xa.axpby_into(e, Dest::scaled(&mut x_dst, 1.0, 0.0))
                .unwrap()
        }),
        "adjoint copy: the copy forks"
    );
    assert!(
        forks_on_one_root(&mut engine, "trace_pairs_into at beta = 0", |e| {
            square
                .trace_pairs_into(e, &pairs, Dest::scaled(&mut traced, 1.0, 0.0))
                .unwrap()
        }),
        "trace_pairs_into at beta = 0: the copy forks"
    );
}
