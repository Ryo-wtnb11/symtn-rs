use super::calibrate::{bandwidth_ladder, dispatch_ladder, fit_row};
use super::*;
use std::cell::Cell;
use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};

/// An `Auto` team engine's place of `budget` slots; the movement model reads
/// only its budget.
fn place(budget: usize) -> Place<'static> {
    let row = WidthCosts::flat(Duration::ZERO);
    Place::Engine {
        budget,
        team: true,
        strategy: tenferro_cpu::CpuBatchStrategy::Auto,
        row: DispatchCosts::new(row, row, row),
    }
}

/// The movement width of one phase on `p` slots.
fn choose(
    p: usize,
    jobs: usize,
    traffic: f64,
    phase: impl Fn(usize) -> f64,
    dispatch: impl Fn(usize) -> f64,
    bandwidth: impl Fn(usize) -> f64,
) -> usize {
    MovementPhase {
        jobs,
        traffic,
        phase,
        dispatch,
        bandwidth,
    }
    .grant(place(p), p)[0]
}

/// Purpose: tied candidates retain the smaller width; a strict improvement changes it.
#[test]
fn ties_choose_the_smaller_width() {
    for (last, expected) in [(6.0, 2), (5.0, 3)] {
        assert_eq!(
            choose(
                3,
                3,
                0.0,
                |q| [0.0, 12.0, 6.0, last][q],
                |_| 0.0,
                |_| f64::INFINITY
            ),
            expected
        );
    }
}

/// Purpose: serial or indivisible phases never prepare model data.
#[test]
fn serial_choice_reads_no_model_data() {
    for (slots, jobs) in [(1, 8), (8, 1)] {
        assert_eq!(
            choose(
                slots,
                jobs,
                0.0,
                |_| panic!("phase"),
                |_| panic!("dispatch"),
                |_| panic!("bandwidth")
            ),
            1
        );
    }
    assert_eq!(
        choose(2, 2, 0.0, |q| 12.0 / q as f64, |_| 0.0, |_| f64::INFINITY),
        2
    );
}

fn memo_key(constants: &Constants) -> DecisionKey {
    DecisionKey {
        budget: 4,
        carries_team: true,
        generation: constants.generation,
        strategy: tenferro_cpu::CpuBatchStrategy::Auto,
        bytes: core::mem::size_of::<f64>(),
        reads_destination: false,
        replays_plans: true,
        members: 1,
    }
}

/// A phase of `jobs`: their summed counts, and how many they are.
pub(super) fn phase_of(jobs: &[[Counts; CLASSES]]) -> (Summary, usize) {
    let mut phase = Summary::default();
    for job in jobs {
        for (count, &other) in phase.counts.iter_mut().zip(job) {
            *count = count.add(other).unwrap();
        }
    }
    phase.finish().unwrap();
    (phase, jobs.len())
}

/// A phase model whose leaves share its setup and work evenly.
fn even(phase: &Summary, costs: &Costs) -> impl Fn(usize) -> f64 {
    let (setup, work) = components(&phase.counts, costs);
    move |q| (setup + work) / q as f64
}

fn direct_phase_width(
    (phase, jobs): &(Summary, usize),
    constants: &Constants,
    key: DecisionKey,
) -> usize {
    width_with(
        place(key.budget),
        constants,
        key.bytes,
        *jobs,
        phase.working_set as u128,
        phase.logical_traffic(key.reads_destination) as u128,
        || phase.counts.map(|count| count.elements as f64),
        |costs| even(phase, costs),
        |q| constants.item_cost(q),
    )
}

/// Purpose: memoized widths match direct model evaluation over varied
/// structural plans and constants; both inline and split choices occur.
#[test]
fn memoized_widths_match_direct_random_plans_and_constants() {
    let mut seed = 31u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 32
    };
    let mut memo = WidthMemo::default();
    let mut split = false;
    let mut inline = false;
    for _ in 0..64 {
        let mut constants = Constants::reference(HostClass::Generic);
        for row in &mut constants.rows {
            row.a = next() as f64 % 100.0;
            for (_, value) in &mut row.r.points {
                *value = next() as f64 % 30.0 + 0.1;
            }
            for (_, value) in &mut row.e.points {
                *value = next() as f64 % 10.0 + 0.1;
            }
        }
        constants.memory_knees = core::array::from_fn(|c| constants.rows[c].e.memory_knee());
        constants.item_dispatch = (0..=8).map(|_| (next() % 10000) as f64).collect();
        constants.calibrated = true;
        let mut key = memo_key(&constants);
        key.budget = next() as usize % 8 + 1;
        key.reads_destination = next() % 2 != 0;
        key.bytes = if next() % 2 == 0 { 4 } else { 16 };
        let phases: Vec<_> = (0..next() as usize % 5 + 1)
            .map(|_| {
                let jobs: Vec<_> = (0..next() as usize % 16 + 1)
                    .map(|_| {
                        core::array::from_fn(|_| Counts {
                            items: next() % 3 + 1,
                            runs: next() % 50 + 1,
                            elements: next() % 1000 + 1,
                        })
                    })
                    .collect();
                let (mut phase, jobs) = phase_of(&jobs);
                phase.traffic = phase.counts.iter().map(|count| count.elements * 2).sum();
                phase.working_set = phase.traffic;
                phase.destination_reads = phase.traffic / 2;
                (phase, jobs)
            })
            .collect();
        let expected: Vec<_> = phases
            .iter()
            .map(|phase| direct_phase_width(phase, &constants, key))
            .collect();
        split |= expected.iter().any(|&width| width > 1);
        inline |= expected.contains(&1);
        let identity = Arc::new(());
        for _ in 0..2 {
            memo.update(
                key,
                Arc::downgrade(&identity),
                core::iter::once(Duration::ZERO),
                false,
                |widths| {
                    widths.extend(
                        phases
                            .iter()
                            .map(|phase| direct_phase_width(phase, &constants, key)),
                    );
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(memo.current().widths, expected);
        }
    }
    assert!(split && inline);
}

/// Purpose: budget and constants revisions rebuild every phase once;
/// an identical key evaluates no model, and both changes alter a choice.
#[test]
fn memo_recomputes_only_when_budget_or_constants_change() {
    use std::cell::Cell;
    let phase = phase_of(
        &[[Counts {
            items: 1,
            runs: 1,
            elements: 1000000,
        }; CLASSES]; 8],
    );
    let phases = [phase];
    let identity = Arc::new(());
    let mut constants = Constants::reference(HostClass::Generic);
    constants.item_dispatch = vec![0.0; 5];
    constants.calibrated = true;
    let mut key = memo_key(&constants);
    key.budget = 2;
    let mut memo = WidthMemo::default();
    let evaluations = Cell::new(0);
    let mut previous = None;
    for change in 0..3 {
        if change == 1 {
            key.budget = 4;
        }
        if change == 2 {
            constants.item_dispatch.fill(1e9);
            constants.generation = next_generation();
            key.generation = constants.generation;
        }
        evaluations.set(0);
        for replay in 0..2 {
            memo.update(
                key,
                Arc::downgrade(&identity),
                core::iter::once(Duration::ZERO),
                false,
                |widths| {
                    for phase in &phases {
                        evaluations.set(evaluations.get() + 1);
                        widths.push(direct_phase_width(phase, &constants, key));
                    }
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(
                evaluations.replace(0),
                if replay == 0 { phases.len() } else { 0 }
            );
        }
        assert_eq!(
            memo.current().widths,
            phases
                .iter()
                .map(|phase| direct_phase_width(phase, &constants, key))
                .collect::<Vec<_>>()
        );
        if let Some(previous) = previous {
            assert_ne!(memo.current().widths, previous);
        }
        previous = Some(memo.current().widths.clone());
    }
}

/// Purpose: schedule, gate, policy, scalar, writer, fill and member inputs
/// invalidate that structure's entry; unchanged inputs are the warm control.
#[test]
fn memo_invalidates_every_other_decision_input() {
    let constants = Constants::reference(HostClass::Generic);
    let base = memo_key(&constants);
    let identity = Arc::new(());
    let other_identity = Arc::new(());
    let variants = [
        DecisionKey {
            carries_team: false,
            ..base
        },
        DecisionKey {
            strategy: tenferro_cpu::CpuBatchStrategy::Inner,
            ..base
        },
        DecisionKey {
            bytes: base.bytes * 2,
            ..base
        },
        DecisionKey {
            reads_destination: true,
            ..base
        },
        DecisionKey {
            replays_plans: false,
            ..base
        },
        DecisionKey { members: 2, ..base },
    ];
    for (key, id, cost) in variants
        .into_iter()
        .map(|key| (key, &identity, Duration::ZERO))
        .chain([
            (base, &other_identity, Duration::ZERO),
            (base, &identity, Duration::from_nanos(1)),
        ])
    {
        let mut memo = WidthMemo::default();
        memo.update(
            base,
            Arc::downgrade(&identity),
            core::iter::once(Duration::ZERO),
            false,
            |widths| {
                widths.push(1);
                Ok(())
            },
        )
        .unwrap();
        memo.update(
            key,
            Arc::downgrade(id),
            core::iter::once(cost),
            false,
            |widths| {
                widths.push(2);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(memo.current().widths, [2]);
        memo.update(
            key,
            Arc::downgrade(id),
            core::iter::once(cost),
            false,
            |_| panic!("warm key rebuilt"),
        )
        .unwrap();
    }
}

/// Purpose: a hit promotes its structure before bounded LRU replacement;
/// the untouched least-recent entry is the eviction control.
#[test]
fn memo_promotes_hits_before_evicting_the_lru_structure() {
    let key = memo_key(&Constants::reference(HostClass::Generic));
    let identities: Vec<_> = (0..=MAX_DECISIONS).map(|_| Arc::new(())).collect();
    let mut memo = WidthMemo::default();
    for (index, identity) in identities[..MAX_DECISIONS].iter().enumerate() {
        memo.update(
            key,
            Arc::downgrade(identity),
            core::iter::empty(),
            false,
            |widths| {
                widths.push(index);
                Ok(())
            },
        )
        .unwrap();
    }
    memo.update(
        key,
        Arc::downgrade(&identities[0]),
        core::iter::empty(),
        false,
        |_| panic!("live structure rebuilt"),
    )
    .unwrap();
    memo.update(
        key,
        Arc::downgrade(&identities[MAX_DECISIONS]),
        core::iter::empty(),
        false,
        |widths| {
            widths.push(MAX_DECISIONS);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(memo.entries.len(), MAX_DECISIONS);
    memo.update(
        key,
        Arc::downgrade(&identities[0]),
        core::iter::empty(),
        false,
        |_| panic!("promoted structure evicted"),
    )
    .unwrap();
    let rebuilt = Cell::new(false);
    memo.update(
        key,
        Arc::downgrade(&identities[1]),
        core::iter::empty(),
        false,
        |_| {
            rebuilt.set(true);
            Ok(())
        },
    )
    .unwrap();
    assert!(rebuilt.get());
}

/// Purpose: a dead structure is replaced before a live LRU structure.
#[test]
fn memo_reuses_dead_structure_before_live_lru() {
    let key = memo_key(&Constants::reference(HostClass::Generic));
    let mut identities: Vec<_> = (0..MAX_DECISIONS).map(|_| Some(Arc::new(()))).collect();
    let mut memo = WidthMemo::default();
    for identity in &identities {
        memo.update(
            key,
            Arc::downgrade(identity.as_ref().unwrap()),
            core::iter::empty(),
            false,
            |widths| {
                widths.push(1);
                Ok(())
            },
        )
        .unwrap();
    }
    identities[MAX_DECISIONS - 1] = None;
    let replacement = Arc::new(());
    memo.update(
        key,
        Arc::downgrade(&replacement),
        core::iter::empty(),
        false,
        |widths| {
            widths.push(1);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(memo.entries.len(), MAX_DECISIONS);
    memo.update(
        key,
        Arc::downgrade(identities[0].as_ref().unwrap()),
        core::iter::empty(),
        false,
        |_| panic!("live LRU evicted before dead structure"),
    )
    .unwrap();
}

/// Purpose: the total-slot bandwidth floor applies equally to inline and
/// split candidates; removing the floor allows the widest choice.
#[test]
fn aggregate_bandwidth_uses_all_slots_at_every_width() {
    assert_eq!(
        choose(
            4,
            8,
            1000.0,
            |q| 100.0 / q as f64,
            |_| 0.0,
            |slots| {
                assert_eq!(slots, 4);
                1.0
            }
        ),
        1
    );
    assert_eq!(
        choose(
            4,
            8,
            1000.0,
            |q| 100.0 / q as f64,
            |_| 0.0,
            |_| f64::INFINITY
        ),
        4
    );
}

/// Purpose: only approved candidate widths and the actual token budget are
/// considered, never an unlisted job-count cap.
#[test]
fn candidate_widths_use_the_approved_ladder_and_budget() {
    assert_eq!(
        choose(7, 5, 0.0, |q| 100.0 / q as f64, |_| 0.0, |_| f64::INFINITY),
        4
    );
    assert_eq!(
        choose(7, 7, 0.0, |q| 100.0 / q as f64, |_| 0.0, |_| f64::INFINITY),
        7
    );
}

/// Purpose: fused member ranges pay setup once per role and range; the
/// per-member setup model is the control with a different total.
#[test]
fn member_ranges_price_setup_at_the_executed_width() {
    let (phase, _) = phase_of(&[[
        Counts {
            items: 1,
            runs: 1,
            elements: 2,
        },
        Counts::default(),
        Counts::default(),
        Counts::default(),
    ]]);
    let costs = [(1.0, 1.0, 1.0); CLASSES];
    assert_eq!(member_phase(&phase, &costs, 4)(1), 13.0);
    assert_eq!(member_phase(&phase, &costs, 4)(2), 7.0);
    assert_ne!(member_phase(&phase, &costs, 4)(2), 8.0);
}

/// Purpose: an engine view takes a token-built decision of its key under
/// another dispatch row as current, without a rebuild, and the token's
/// own row hits it; a token under another row is the control that
/// rebuilds.
#[test]
fn a_view_takes_the_token_built_decision_of_its_key() {
    let constants = Constants::reference(HostClass::Generic);
    let key = memo_key(&constants);
    let identity = Arc::new(());
    let (token_row, view_row) = (Duration::from_nanos(200), Duration::from_nanos(100));
    let mut memo = WidthMemo::default();
    let update = |memo: &mut WidthMemo, row, minted, rebuild: Option<usize>| {
        memo.update(
            key,
            Arc::downgrade(&identity),
            core::iter::once(row),
            minted,
            |widths| {
                widths.push(rebuild.expect("no rebuild"));
                Ok(())
            },
        )
        .unwrap();
        memo.current().widths.clone()
    };
    assert_eq!(update(&mut memo, token_row, true, Some(1)), [1]);
    assert_eq!(update(&mut memo, view_row, false, None), [1]);
    assert_eq!(update(&mut memo, token_row, true, None), [1]);
    assert_eq!(update(&mut memo, view_row, true, Some(2)), [2]);
}

/// Purpose: one runnable job bypasses preparation even on a wider token;
/// one slot is the matching control for a phase with multiple jobs.
#[test]
fn effective_single_width_skips_cost_preparation() {
    for (slots, jobs) in [(8, 1), (1, 8)] {
        let mut engine = tenferro_cpu::CpuEngine::new(
            tenferro_cpu::Pool::builder()
                .threads(slots)
                .build()
                .unwrap(),
        );
        crate::host_pool::lane_region(
            &mut engine,
            crate::host_pool::HostPoolSite::Replay,
            |exec| {
                assert_eq!(
                    width::<f64, _>(
                        &Place::Exec(&exec),
                        None,
                        jobs,
                        0,
                        0,
                        || panic!("element preparation"),
                        |_| -> fn(usize) -> f64 { panic!("cost preparation") }
                    ),
                    1
                );
            },
        )
        .unwrap();
    }
}

/// Purpose: widths between measured knots retain the bandwidth roof;
/// an entirely unmeasured ladder is the only infinity fallback.
#[test]
fn bandwidth_interpolates_the_measured_ladder() {
    let mut values = [f64::INFINITY; 9];
    for (q, value) in [(2, 10.0), (4, 30.0), (8, 70.0)] {
        values[q] = value;
    }
    interpolate_bandwidth(&mut values);
    assert_eq!(
        values,
        [10.0, 10.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
    );
    let mut empty = [f64::INFINITY; 3];
    interpolate_bandwidth(&mut empty);
    assert_eq!(empty, [f64::INFINITY; 3]);
}

/// Purpose: cache-resident bandwidth follows the element curve; applying
/// the memory roof prematurely is the slower negative control.
#[test]
fn cache_resident_bandwidth_uses_the_element_curve() {
    let traffic = 128.0 * 16.0;
    let mut constants = Constants::reference(HostClass::Generic);
    // Synthetic cache and memory rows: e=2 through 2048 bytes, then e=8.
    constants.rows = [Row {
        a: 0.0,
        r: Curve {
            points: [(1, 0.0), (2, 0.0), (4, 0.0)],
            online: None,
        },
        e: Curve {
            points: core::array::from_fn(|i| (64 << i, if i < 6 { 2.0 } else { 8.0 })),
            online: None,
        },
    }; CLASSES];
    constants.memory_knees = constants.rows.map(|row| row.e.memory_knee());
    constants.bandwidth = vec![16.0; 5];
    let elements = [128.0, 0.0, 0.0, 0.0];
    let bandwidth = phase_bandwidth(traffic, traffic, elements, &constants);
    assert_eq!(traffic / bandwidth(4), 128.0 * 2.0 / 4.0);
    assert!(traffic / constants.bandwidth[4] > traffic / bandwidth(4));
}

/// Purpose: memory-resident phases stop gaining width above the measured
/// aggregate plateau; cache-resident work is the control without this cap.
#[test]
fn memory_resident_bandwidth_stops_at_saturation() {
    let mut constants = Constants::reference(HostClass::Generic);
    constants.bandwidth = vec![
        f64::INFINITY,
        f64::INFINITY,
        60.0,
        80.0,
        80.0,
        80.0,
        80.0,
        80.0,
        80.0,
    ];
    let traffic = (128 << 20) as f64;
    let elements = [traffic / 16.0, 0.0, 0.0, 0.0];
    let bandwidth = phase_bandwidth(traffic, traffic, elements, &constants);
    assert_eq!(bandwidth(4), 80.0);
    let sum = elements[0] * constants.rows[0].e.at(traffic);
    assert_eq!(
        choose(8, 8, traffic, |q| sum / q as f64, |_| 0.0, bandwidth),
        2
    );
    assert!(phase_bandwidth((4 << 20) as f64, traffic, elements, &constants)(4) > 80.0);
}

/// Purpose: a too-slow or decreasing measurement is rejected before interpolation;
/// a ladder meeting the same minimum and order is retained.
#[test]
fn invalid_saturated_measurements_are_rejected() {
    let mut values = [f64::INFINITY, f64::INFINITY, 40.0, 100.0, 80.0, 120.0];
    validate_bandwidth(&mut values, 50.0);
    assert_eq!(values[2], f64::INFINITY);
    assert_eq!(values[4], f64::INFINITY);
    interpolate_bandwidth(&mut values);
    assert_eq!(values, [100.0, 100.0, 100.0, 100.0, 110.0, 120.0]);
    let mut valid = [f64::INFINITY, f64::INFINITY, 60.0, 100.0, 100.0, 120.0];
    validate_bandwidth(&mut valid, 50.0);
    assert_eq!(&valid[2..], &[60.0, 100.0, 100.0, 120.0]);
}

/// Purpose: only active element curves determine the cache knee, and a
/// phase-specific minimum rejects low prefix knots while retaining later ones.
#[test]
fn saturation_uses_active_curves_and_their_memory_rate() {
    let mut constants = Constants::reference(HostClass::Generic);
    assert_eq!(
        constants.memory_knees[..2],
        [(64 << 20) as f64, (32 << 20) as f64]
    );
    constants.bandwidth = vec![10.0, 10.0, 10.0, 80.0, 80.0];
    let elements = [0.0, 1000.0, 0.0, 0.0];
    assert_eq!(
        phase_bandwidth((48 << 20) as f64, 16000.0, elements, &constants)(4),
        80.0
    );
    assert!(phase_bandwidth((24 << 20) as f64, 16000.0, elements, &constants)(4) > 80.0);
    assert_eq!(
        phase_bandwidth((48 << 20) as f64, 16000.0, elements, &constants)(3),
        80.0
    );
    constants.bandwidth[3..].fill(10.0);
    assert!(phase_bandwidth((48 << 20) as f64, 16000.0, elements, &constants)(3) > 10.0);
}

/// Purpose: noise after the knee must not admit a cap below the current
/// single-thread rate; a cap above that rate remains usable.
#[test]
fn saturated_cap_cannot_undercut_a_faster_curve_knot() {
    let mut constants = Constants::reference(HostClass::Generic);
    constants.bandwidth = vec![27.0; 5];
    let elements = [0.0, 1000.0, 0.0, 0.0];
    let actual = phase_bandwidth((64 << 20) as f64, 16000.0, elements, &constants)(4);
    assert!(actual > 27.0);
    constants.bandwidth.fill(40.0);
    assert_eq!(
        phase_bandwidth((64 << 20) as f64, 16000.0, elements, &constants)(4),
        40.0
    );
}

/// Purpose: mixed classes and logical read traffic use the same weighted
/// element time as the serial model; a one-class phase is the control.
#[test]
fn mixed_curves_weight_the_serial_element_rate() {
    let constants = Constants::reference(HostClass::Generic);
    let working_set = 7376896.0;
    let elements = [100.0, 200.0, 300.0, 400.0];
    let traffic = 24000.0;
    let expected =
        400.0 * constants.rows[0].e.at(working_set) + 600.0 * constants.rows[1].e.at(working_set);
    let actual = phase_bandwidth(working_set, traffic, elements, &constants)(4);
    assert!((traffic / actual - expected / 4.0).abs() < 1e-12);
    let one = phase_bandwidth(working_set, traffic, [1000.0, 0.0, 0.0, 0.0], &constants)(4);
    assert_ne!(actual, one);
}

/// Purpose: online run and element curves keep measured knots and follow
/// the reference shape, scaled at the last measured knot, beyond them.
#[test]
fn online_curve_tails_preserve_reference_shape() {
    let close = |actual: f64, expected: f64| {
        assert!((actual - expected).abs() <= 32.0 * f64::EPSILON * expected.abs().max(1.0));
    };
    let mut run = CI_ROWS[1].r;
    run.online = Some([(1024, 1.0), (8192, 2.0), (65536, 4.0)]);
    close(run.at(8192.0), 2.0);
    close(run.at(65536.0), 4.0);
    close(run.at(4194304.0), 4.0 * 1.230226508449 / 1.334474262286);
    assert_ne!(run.at(4194304.0), 4.0);
    let mut element = CI_ROWS[0].e;
    element.online = Some([(65536, 0.5), (1048576, 1.0), (4194304, 2.0)]);
    close(element.at(1048576.0), 1.0);
    close(element.at(4194304.0), 2.0);
    close(
        element.at(134217728.0),
        2.0 * 0.3517858496209 / 0.1558782935818,
    );
    assert_ne!(element.at(134217728.0), 2.0);
}

/// One-run and many-run samples of the contiguous class with setup 7 ns,
/// element costs shaped like a measured Xeon row (2.6-4x the reference)
/// and per-run slopes `slope`, as `measure_row` takes them.
fn contiguous_samples(element: [f64; 3], slope: [f64; 3]) -> (f64, f64, f64, [f64; 3]) {
    let (empty, a, small) = (100.0, 7.0, 0.2);
    let r0 = slope[0].max(0.0);
    let low = empty + a + r0 + 2.0 * small;
    let high = empty + a + r0 + 16.0 * small;
    let one = core::array::from_fn(|i| {
        empty + a + slope[i].max(0.0) + element[i] * (ONLINE_WORKING_SETS[i] / 16) as f64
    });
    (empty, low, high, one)
}

/// Purpose: a per-run slope below resolution (negative) fits r = 0 and
/// keeps the measured setup and element costs, not the reference row's;
/// the old all-terms-nonnegative rejection is the negative control that
/// discarded this row. A non-positive element cost still rejects.
#[test]
fn negative_run_slopes_fit_zero_and_keep_measured_elements() {
    let close = |actual: f64, expected: f64| assert!((actual - expected).abs() < 1e-9);
    let element = [0.229, 0.424, 0.619];
    let slope = [1.9, -9.0, -42.9];
    let (empty, low, high, one) = contiguous_samples(element, slope);
    // The previous fit accepted a row only if every unconstrained term
    // was nonnegative, so these samples fell back to the reference row.
    assert!(!slope.iter().all(|&r| r >= 0.0));
    let row = fit_row(0, empty, low, high, one, slope).unwrap();
    close(row.a, 7.0);
    let run = row.r.online.unwrap();
    let fitted = row.e.online.unwrap();
    for (i, &expected) in element.iter().enumerate() {
        let bytes = ONLINE_WORKING_SETS[i] as f64;
        close(run[i].1, slope[i].max(0.0));
        close(fitted[i].1, expected);
        close(row.e.at(bytes), expected);
        assert!(row.e.at(bytes) > 2.0 * CI_ROWS[0].e.at(bytes));
    }

    let (empty, low, high, one) = contiguous_samples(element, [1.9, 3.0, 4.0]);
    // A setup below resolution (here -3 ns) fits a = 0.
    let negative_setup = fit_row(0, empty, low - 10.0, high - 10.0, one, [1.9, 3.0, 4.0]).unwrap();
    assert_eq!(negative_setup.a, 0.0);
    assert!(negative_setup.e.online.unwrap().iter().all(|p| p.1 > 0.0));
    assert!(fit_row(0, empty, low, high, one, [1.9, f64::NAN, 4.0]).is_none());

    let (empty, low, high, one) = contiguous_samples([0.229, -0.01, 0.619], slope);
    assert!(fit_row(0, empty, low, high, one, slope).is_none());
}

/// Purpose: a bandwidth ladder measured on a fixture smaller than the
/// knee caps every phase at least that large; an unmeasured fixture size
/// is the control that applies the cap only from the knee.
#[test]
fn bandwidth_cap_applies_from_the_measured_fixture_size() {
    let mut constants = Constants::reference(HostClass::Generic);
    constants.bandwidth = vec![f64::INFINITY, f64::INFINITY, 60.0, 80.0, 80.0];
    let working_set = (16 << 20) as f64;
    let elements = [working_set / 16.0, 0.0, 0.0, 0.0];
    assert!(working_set < constants.memory_knees[0]);
    constants.bandwidth_bytes = (8 << 20) as f64;
    assert_eq!(
        phase_bandwidth(working_set, working_set, elements, &constants)(4),
        80.0
    );
    assert!(phase_bandwidth((4 << 20) as f64, working_set, elements, &constants)(4) > 80.0);
    constants.bandwidth_bytes = f64::INFINITY;
    assert!(phase_bandwidth(working_set, working_set, elements, &constants)(4) > 80.0);
}

/// Purpose: saturated model counts still feed a finite cost and valid width;
/// ordinary counts are the control exercising the same decision path.
#[test]
fn saturated_summary_keeps_a_valid_width() {
    for count in [1, usize::MAX] {
        let mut summary = Summary::default();
        for _ in 0..2 {
            summary
                .push(
                    0,
                    crate::movement_counts::Point {
                        runs: count,
                        elements: count,
                    },
                )
                .unwrap();
        }
        summary.finish().unwrap();
        let phase = even(&summary, &[(1.0, 1.0, 1.0); CLASSES]);
        assert!(phase(1).is_finite());
        assert!((1..=4).contains(&choose(4, 2, 0.0, phase, |_| 1.0, |_| f64::INFINITY)));
    }
}

/// Purpose: admission reserves ladder bytes without allocating, and never undercharges actual capacity.
#[test]
fn ladder_reservation_is_charged_before_allocation() {
    let mut constants = Constants::reference(HostClass::Generic);
    constants.reserved_entries = 4;
    assert_eq!(constants.bandwidth.capacity(), 0);
    assert_eq!(
        constants.retained_bytes(),
        2 * constants.reserved_entries * std::mem::size_of::<f64>()
    );
    constants.bandwidth = Vec::with_capacity(3 * constants.reserved_entries);
    constants.item_dispatch = Vec::with_capacity(2 * constants.reserved_entries);
    assert_eq!(
        constants.retained_bytes(),
        (constants.bandwidth.capacity() + constants.item_dispatch.capacity())
            * std::mem::size_of::<f64>()
    );
}

/// Purpose: a failed calibration is retried at each later region until
/// one succeeds, and a calibrated entry is not measured again.
#[test]
fn a_failed_calibration_is_retried_until_it_succeeds() {
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    let calls = Cell::new(0);
    for expected in [false, true, true] {
        region_with(
            &mut engine,
            |_, _| {
                calls.set(calls.get() + 1);
                calls.get() == 2
            },
            |entry| {
                entry.enter(true, |_, constants| {
                    assert_eq!(constants.unwrap().calibrated, expected);
                    Ok(())
                })
            },
        )
        .unwrap();
    }
    assert_eq!(calls.get(), 2);
    assert_eq!(
        movement_calibration_status(&mut engine),
        Some(MovementCalibration::Calibrated)
    );
}

/// Purpose: an entry whose calibrations keep failing is not settled: after
/// its immediate attempts it runs serially on a doubling back-off, retries
/// at the scheduled region, and calibrates for good once a retry succeeds.
/// Each state is observable through the status.
#[test]
fn a_failing_calibration_backs_off_and_retries_until_it_succeeds() {
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    assert_eq!(
        movement_calibration_status(&mut engine),
        Some(MovementCalibration::Pending)
    );
    let calls = Cell::new(0);
    // Calibrations 1-3 run at regions 1-3, then 4 after 2 serial regions
    // (region 6) and 5 after 4 more (region 11); the fifth succeeds.
    let measured_at = [1, 2, 3, 6, 11];
    for region in 1..=14 {
        let before = calls.get();
        region_with(
            &mut engine,
            |_, _| {
                calls.set(calls.get() + 1);
                calls.get() == measured_at.len()
            },
            |entry| entry.enter(true, |_, _| Ok(())),
        )
        .unwrap();
        assert_eq!(
            calls.get() > before,
            measured_at.contains(&region),
            "region {region}"
        );
        let expected = if region >= 11 {
            MovementCalibration::Calibrated
        } else {
            MovementCalibration::Failed {
                attempts: calls.get(),
            }
        };
        assert_eq!(
            movement_calibration_status(&mut engine),
            Some(expected),
            "region {region}"
        );
    }
}

/// Purpose: the status is `None` where the model prices no region.
#[test]
fn a_serial_engine_has_no_calibration_status() {
    assert_eq!(
        movement_calibration_status(&mut tenferro_cpu::CpuEngine::serial()),
        None
    );
}

/// Purpose: every bandwidth width has its D_item measured (the ladder is
/// a subset of the dispatch ladder) and the budget is always measured;
/// a width outside the dispatch ladder (128 of 192 slots) is the control
/// the bandwidth ladder skips.
#[test]
fn bandwidth_widths_are_dispatch_widths() {
    for budget in [2, 3, 8, 24, 96, 97, 192, 256] {
        let dispatch: Vec<_> = dispatch_ladder(budget).collect();
        let bandwidth: Vec<_> = bandwidth_ladder(budget).collect();
        assert!(bandwidth.iter().all(|q| dispatch.contains(q)), "p={budget}");
        assert_eq!(bandwidth.last(), Some(&budget), "p={budget}");
    }
    assert!(!dispatch_ladder(192).any(|q| q == 128));
    assert!(!bandwidth_ladder(192).any(|q| q == 128));
}

/// Purpose: accepted online constants outrank references and survive warm reentry.
#[test]
fn accepted_online_constants_are_reused() {
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    let calls = Cell::new(0);
    for _ in 0..2 {
        region_with(
            &mut engine,
            |_, constants| {
                calls.set(calls.get() + 1);
                constants.rows[0].a += 1.0;
                constants.item_dispatch[2] = 110.0;
                true
            },
            |entry| {
                entry.enter(true, |_, constants| {
                    let constants = constants.unwrap();
                    let rows = constants.rows;
                    assert_eq!(rows[0].a, CI_ROWS[0].a + 1.0);
                    assert_ne!(rows[0].a, CI_ROWS[0].a);
                    assert_eq!(rows[1], CI_ROWS[1]);
                    assert!(constants.calibrated);
                    assert_eq!(constants.item_cost(2), 110.0);
                    Ok(())
                })
            },
        )
        .unwrap();
    }
    assert_eq!(calls.get(), 1);
}

/// Purpose: serial engines skip calibration and retained state entirely.
#[test]
fn serial_engine_keeps_no_calibration_entry() {
    let mut engine = tenferro_cpu::CpuEngine::serial();
    region_with(
        &mut engine,
        |_, _| panic!("serial calibration"),
        |entry| {
            entry.enter(true, |_, constants| {
                assert!(constants.is_none());
                Ok(())
            })
        },
    )
    .unwrap();
    assert_eq!(symtn_dense::engine_slot::retained_bytes(&mut engine), 0);
}

/// A profile holding `budget`'s movement entry: setup 9 ns on both rows,
/// `D_item` of 250 ns at every width.
fn profile_with_movement(budget: usize) -> machine_profile::MachineProfile {
    let widths = |price: &str| vec![price; budget + 1].join(" ");
    let mut text = format!(
        "[entry]\ntable = {}\nmodel = {}\n",
        machine_profile::MOVEMENT_TABLE,
        machine_profile::MOVEMENT_MODEL
    );
    for (name, value) in machine_profile::cpu_key(budget) {
        text += &format!("key {name} = {value}\n");
    }
    text += &format!(
        "value a = 9 9\nvalue run = 1 1 1 1 1 1\nvalue element = 0.1 0.1 0.1 0.1 0.1 0.1\n\
         value bandwidth = {}\nvalue bandwidth_bytes = 8388608\n\
         value item_dispatch = {}\n",
        widths("4"),
        widths("250")
    );
    machine_profile::MachineProfile::parse("", &text)
}

/// A matching profile entry replaces the online calibration: the engine
/// reads its constants and never measures.
#[test]
fn profile_entry_skips_calibration() {
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    machine_profile::set_machine_profile(&mut engine, Some(profile_with_movement(2)));
    region_with(
        &mut engine,
        |_, _| panic!("a matched entry is not measured"),
        |entry| {
            entry.enter(true, |_, constants| {
                let constants = constants.unwrap();
                assert!(constants.calibrated);
                assert_eq!(constants.rows[0].a, 9.0);
                assert_eq!(constants.item_cost(2), 250.0);
                Ok(())
            })
        },
    )
    .unwrap();
}

/// An entry of another budget does not match: the engine calibrates
/// online.
#[test]
fn other_budget_calibrates_online() {
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    machine_profile::set_machine_profile(&mut engine, Some(profile_with_movement(3)));
    let calls = Cell::new(0);
    region_with(
        &mut engine,
        |_, _| {
            calls.set(calls.get() + 1);
            true
        },
        |entry| entry.enter(true, |_, _| Ok(())),
    )
    .unwrap();
    assert_eq!(calls.get(), 1);
}

/// Constants the engine already holds outrank a matching entry.
#[test]
fn held_constants_outrank_profile() {
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    install_test_constants(&mut engine, Some(5.0));
    machine_profile::set_machine_profile(&mut engine, Some(profile_with_movement(2)));
    region_with(
        &mut engine,
        |_, _| panic!("installed constants are not measured"),
        |entry| {
            entry.enter(true, |_, constants| {
                assert_eq!(constants.unwrap().item_cost(2), 5.0);
                Ok(())
            })
        },
    )
    .unwrap();
}
