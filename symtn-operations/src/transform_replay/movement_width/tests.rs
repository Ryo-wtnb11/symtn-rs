use super::calibrate::{
    bandwidth_ladder, dispatch_ladder, fit_row, leaf_share, movement_calibration_settled,
};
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
        destination_len: 0,
        destination_capacity: 0,
        members: 1,
    }
}

fn direct_phase_width(phase: &Summary, constants: &Constants, key: DecisionKey) -> usize {
    width_with(
        place(key.budget),
        constants,
        key.bytes,
        phase.prefix.len(),
        phase.working_set as u128,
        phase.logical_traffic(key.reads_destination) as u128,
        || phase.counts.map(|count| count.elements as f64),
        |slots, elements| key.carries_team && key.replays_plans && elements >= slots,
        |costs| fixed(phase, costs),
        |q| constants.item_cost(q),
        |s| constants.plan_cost(s),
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
        constants.plan_dispatch = (0..=8).map(|_| (next() % 10000) as f64).collect();
        constants.calibrated = true;
        let mut key = memo_key(&constants);
        key.budget = next() as usize % 8 + 1;
        key.reads_destination = next() % 2 != 0;
        key.bytes = if next() % 2 == 0 { 4 } else { 16 };
        let phases: Vec<_> = (0..next() as usize % 5 + 1)
            .map(|_| {
                let jobs: Vec<_> = (0..next() as usize % 16 + 1)
                    .map(|_| {
                        let counts = core::array::from_fn(|_| Counts {
                            items: next() % 3 + 1,
                            runs: next() % 50 + 1,
                            elements: next() % 1000 + 1,
                        });
                        Job {
                            planned: if next() % 2 == 0 {
                                counts
                            } else {
                                [Counts::default(); CLASSES]
                            },
                            counts,
                            ..Job::default()
                        }
                    })
                    .collect();
                let mut phase = compiled_jobs(&jobs);
                phase.traffic = phase.counts.iter().map(|count| count.elements * 2).sum();
                phase.working_set = phase.traffic;
                phase.destination_reads = phase.traffic / 2;
                phase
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
                |widths, _| {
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
    let phase = compiled_jobs(&vec![
        Job {
            counts: [Counts {
                items: 1,
                runs: 1,
                elements: 1000000
            }; CLASSES],
            ..Job::default()
        };
        8
    ]);
    let phases = [phase];
    let identity = Arc::new(());
    let mut constants = Constants::reference(HostClass::Generic);
    constants.item_dispatch = vec![0.0; 5];
    constants.plan_dispatch = vec![0.0; 5];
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
            constants.plan_dispatch.fill(1e9);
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
                |widths, _| {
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
        DecisionKey {
            destination_len: 1,
            ..base
        },
        DecisionKey {
            destination_capacity: 1,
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
            |widths, _| {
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
            |widths, _| {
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
            |_, _| panic!("warm key rebuilt"),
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
            |widths, _| {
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
        |_, _| panic!("live structure rebuilt"),
    )
    .unwrap();
    memo.update(
        key,
        Arc::downgrade(&identities[MAX_DECISIONS]),
        core::iter::empty(),
        false,
        |widths, _| {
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
        |_, _| panic!("promoted structure evicted"),
    )
    .unwrap();
    let rebuilt = Cell::new(false);
    memo.update(
        key,
        Arc::downgrade(&identities[1]),
        core::iter::empty(),
        false,
        |_, _| {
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
            |widths, _| {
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
        |widths, _| {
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
        |_, _| panic!("live LRU evicted before dead structure"),
    )
    .unwrap();
}

/// The planned extremes of a job whose roles of one class are equal.
fn job_roles(job: &Job) -> Planned {
    let mut roles = Planned::default();
    for (class, count) in job.planned.iter().enumerate() {
        if let (Some(runs), Some(elements)) = (
            count.runs.checked_div(count.items),
            count.elements.checked_div(count.items),
        ) {
            roles.role(
                class,
                crate::movement_counts::Point {
                    runs: runs as usize,
                    elements: elements as usize,
                },
            );
        }
    }
    roles
}

pub(super) fn compiled_jobs(jobs: &[Job]) -> Summary {
    let mut phase = Summary::default();
    for job in jobs {
        for (count, other) in phase.counts.iter_mut().zip(job.counts) {
            *count = count.add(other).unwrap();
        }
        for (count, other) in phase.planned.iter_mut().zip(job.planned) {
            *count = count.add(other).unwrap();
        }
        phase.record_job(&job.counts).unwrap();
        phase.prefix.last_mut().unwrap().roles = job_roles(job);
    }
    phase.finish().unwrap();
    phase
}

pub(super) fn uniform_job(items: u64, elements: u64, runs: u64, planned: bool) -> Job {
    let mut counts = [Counts::default(); CLASSES];
    counts[0] = Counts {
        items,
        runs: runs * items,
        elements: elements * items,
    };
    Job {
        counts,
        planned: if planned {
            counts
        } else {
            [Counts::default(); CLASSES]
        },
        ..Job::default()
    }
}

fn synthetic_choice(phase: &Summary, budget: usize, admit: bool) -> (usize, Vec<f64>) {
    let costs = [(0.0, 0.0, 1.0); CLASSES];
    let dispatch = |_| 1.0;
    let bandwidth = |_| f64::INFINITY;
    let admits = |_, _| admit;
    let prices = Prices {
        bytes: 8.0,
        dispatch: &dispatch,
        bandwidth: &bandwidth,
        admits: &admits,
    };
    let model = super::fixed(phase, &costs);
    let chosen = choose(
        budget,
        phase.prefix.len(),
        0.0,
        |q| model(q, budget, &prices),
        dispatch,
        bandwidth,
    );
    let times = (1..=budget.min(phase.prefix.len()))
        .map(|q| if q > 1 { 1.0 } else { 0.0 } + model(q, budget, &prices))
        .collect();
    (chosen, times)
}

/// Purpose: large admitted roles keep leaves with inner fan-out; withholding
/// that credit is the serial-item control that splits into outer leaves
/// instead, as far as the heaviest job (216 elements) allows.
#[test]
fn large_planned_roles_choose_leaves_with_inner_fanout() {
    let phase = compiled_jobs(&[1, 4, 9, 4, 1].map(|items| uniform_job(items, 24, 0, true)));
    assert_eq!(
        synthetic_choice(&phase, 2, true),
        (1, vec![19.0 + 456.0 / 2.0, 1.0 + 336.0])
    );
    assert_eq!(
        synthetic_choice(&phase, 4, true),
        (
            1,
            vec![
                19.0 + 456.0 / 4.0,
                1.0 + 14.0 + 336.0 / 2.0,
                1.0 + 216.0,
                1.0 + 216.0
            ]
        )
    );
    assert_eq!(
        synthetic_choice(&phase, 2, false),
        (2, vec![456.0, 1.0 + 336.0])
    );
    assert_eq!(
        synthetic_choice(&phase, 4, false),
        (3, vec![456.0, 1.0 + 336.0, 1.0 + 216.0, 1.0 + 216.0])
    );
}

/// Purpose: distributed serial work still pays for outer splitting; dispatch
/// dominating its total time is the inline control.
#[test]
fn dominant_serial_job_and_small_jobs_split() {
    let mut jobs = vec![uniform_job(1, 10, 1, false); 100];
    jobs[0] = uniform_job(1, 1000, 1, false);
    let phase = compiled_jobs(&jobs);
    let costs = [(0.0, 0.0, 1.0); CLASSES];
    for budget in [2, 4] {
        for (dispatch_ns, split) in [(10.0, true), (2000.0, false)] {
            let dispatch = |_| dispatch_ns;
            let bandwidth = |_| f64::INFINITY;
            let prices = Prices {
                bytes: 8.0,
                dispatch: &dispatch,
                bandwidth: &bandwidth,
                admits: &|_, _| true,
            };
            let model = super::fixed(&phase, &costs);
            let chosen = choose(
                budget,
                jobs.len(),
                0.0,
                |q| model(q, budget, &prices),
                dispatch,
                bandwidth,
            );
            assert_eq!(chosen > 1, split);
        }
    }
}

/// Purpose: a dominant admitted role retains inner fan-out while distributed
/// work still splits at four slots; serial item pricing exhausts outer slots.
#[test]
fn dominant_admitted_roles_keep_a_split_with_inner_fanout() {
    let mut jobs = vec![uniform_job(1, 20, 0, true); 12];
    jobs[0] = uniform_job(1, 100, 0, true);
    let phase = compiled_jobs(&jobs);
    assert_eq!(
        synthetic_choice(&phase, 2, true),
        (2, vec![12.0 + 320.0 / 2.0, 1.0 + 160.0])
    );
    assert_eq!(
        synthetic_choice(&phase, 4, true),
        (
            2,
            vec![
                12.0 + 320.0 / 4.0,
                1.0 + 8.0 + 160.0 / 2.0,
                1.0 + 120.0,
                1.0 + 100.0
            ]
        )
    );
    assert_eq!(
        synthetic_choice(&phase, 4, false),
        (4, vec![320.0, 1.0 + 160.0, 1.0 + 120.0, 1.0 + 100.0])
    );
}

/// Purpose: small gated roles use every outer slot; a single ownership
/// job is the indivisible control.
#[test]
fn small_roles_choose_the_budget_without_inner_credit() {
    let phase = compiled_jobs(&[uniform_job(1, 24, 0, true); 8]);
    for budget in [2, 4] {
        assert_eq!(
            synthetic_choice(&phase, budget, false),
            (
                budget,
                [
                    8.0 * 24.0,
                    1.0 + 4.0 * 24.0,
                    1.0 + 3.0 * 24.0,
                    1.0 + 2.0 * 24.0
                ][..budget]
                    .to_vec()
            )
        );
        assert_eq!(
            synthetic_choice(
                &compiled_jobs(&[uniform_job(8, 24, 0, true)]),
                budget,
                false
            ),
            (1, vec![8.0 * 24.0])
        );
    }
}

/// Purpose: a leaf credits inner fan-out for the planned roles its slots
/// admit, not only when the phase's smallest role is admitted: one large
/// role among many small ones keeps a leaf of at least two slots when that
/// is predicted faster than the budget's one-slot leaves. Admitting no
/// role (what gating on the phase's smallest role gave here) is the
/// control: job 0 (589,824 of 1,050,624 elements) is alone in leaf 0 at
/// every q >= 2 and runs serially there, so the phase time is constant in
/// q while dispatch grows with q, and the narrowest split, 2, is chosen.
#[test]
fn a_dominant_admitted_role_among_small_roles_keeps_inner_fanout() {
    let mut jobs = vec![uniform_job(1, 2304, 1, true); 201];
    jobs[0] = uniform_job(1, 589_824, 1, true);
    let phase = compiled_jobs(&jobs);
    let costs = [(7.3, 1.48, 0.2228); CLASSES];
    let dispatch = |q: usize| 500.0 + 120.0 * q as f64;
    let bandwidth = |_| f64::INFINITY;
    for budget in [8, 16] {
        for (admits_large, fans_out) in [(true, true), (false, false)] {
            let admits =
                |slots: usize, elements: usize| admits_large && slots >= 2 && elements >= 100_000;
            let prices = Prices {
                bytes: 8.0,
                dispatch: &dispatch,
                bandwidth: &bandwidth,
                admits: &admits,
            };
            let model = super::fixed(&phase, &costs);
            let time = |q| if q > 1 { dispatch(q) } else { 0.0 } + model(q, budget, &prices);
            let chosen = choose(
                budget,
                jobs.len(),
                0.0,
                |q| model(q, budget, &prices),
                dispatch,
                bandwidth,
            );
            if fans_out {
                let dominant = Cell::new(0);
                leaf_max(
                    &phase.prefix,
                    0,
                    jobs.len(),
                    budget,
                    chosen,
                    0,
                    &|range, slots, _| {
                        if range.contains(&0) {
                            dominant.set(slots);
                        }
                        0.0
                    },
                );
                assert!(dominant.get() >= 2);
                assert!(time(chosen) < time(budget));
            } else {
                assert_eq!(chosen, 2);
            }
        }
    }
}

/// Purpose: slot count cannot change a serial-only job; an admitted planned
/// job is the control whose aggregate time decreases on wider leaves.
#[test]
fn serial_only_items_are_independent_of_leaf_slots() {
    let costs = [(1.0, 1.0, 1.0); CLASSES];
    let prices = Prices {
        bytes: 8.0,
        dispatch: &|_| 1.0,
        bandwidth: &|_| f64::INFINITY,
        admits: &|_, _| true,
    };
    let serial = uniform_job(2, 100, 4, false);
    let planned = uniform_job(2, 100, 4, true);
    for slots in [1, 2, 4] {
        assert_eq!(
            prices.leaf(serial, job_roles(&serial), &costs, slots),
            210.0
        );
    }
    let roles = job_roles(&planned);
    assert!(prices.leaf(planned, roles, &costs, 4) < prices.leaf(planned, roles, &costs, 2));
}

/// Purpose: cumulative job components and the planned-extremes tree
/// reproduce independent linear scans for every range and preserve S_q
/// under the same actual leaf partition.
#[test]
fn prefix_leaf_sums_match_random_linear_scans() {
    let mut seed = 17u64;
    for len in 1..30 {
        let jobs = (0..len)
            .map(|_| {
                let counts = core::array::from_fn(|_| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let items = 1 + (seed >> 32) % 4;
                    Counts {
                        items,
                        runs: items * (1 + seed % 19),
                        elements: items * (1 + seed % 31),
                    }
                });
                let planned = core::array::from_fn(|c| {
                    if c % 2 == 0 {
                        counts[c]
                    } else {
                        Counts::default()
                    }
                });
                Job {
                    counts,
                    planned,
                    ..Job::default()
                }
            })
            .collect::<Vec<_>>();
        let phase = compiled_jobs(&jobs);
        let costs = [(2.0, 3.0, 5.0); CLASSES];
        let prices = Prices {
            bytes: 8.0,
            dispatch: &|s| s as f64,
            bandwidth: &|s| 10.0 * s as f64,
            admits: &|_, _| true,
        };
        for q in 1..=len.min(8) {
            let (actual_sum, expected_sum) = (Cell::new(0.0), Cell::new(0.0));
            leaf_max(&phase.prefix, 0, len, 8, q, 0, &|range, slots, _| {
                let mut expected = Job::default();
                for job in &jobs[range.clone()] {
                    for (left, right) in expected.counts.iter_mut().zip(job.counts) {
                        left.items += right.items;
                        left.runs += right.runs;
                        left.elements += right.elements;
                    }
                    for (left, right) in expected.planned.iter_mut().zip(job.planned) {
                        left.items += right.items;
                        left.runs += right.runs;
                        left.elements += right.elements;
                    }
                }
                let roles = jobs[range.clone()]
                    .iter()
                    .fold(Planned::default(), |roles, job| roles.join(job_roles(job)));
                assert_eq!(
                    planned_range(&phase.prefix, &phase.planned_jobs, range.clone()),
                    roles
                );
                let actual = job_range(&phase.prefix, range);
                assert_eq!(actual, expected);
                actual_sum.set(actual_sum.get() + prices.leaf(actual, roles, &costs, slots));
                let linear_time = |counts: &[Counts; CLASSES]| {
                    counts
                        .iter()
                        .map(|c| (2 * c.items + 3 * c.runs + 5 * c.elements) as f64)
                        .sum::<f64>()
                };
                let total = linear_time(&expected.counts);
                let planned = linear_time(&expected.planned);
                let count = expected.planned.iter().map(|c| c.items).sum::<u64>() as f64;
                let traffic = expected
                    .planned
                    .iter()
                    .enumerate()
                    .map(|(c, item)| item.elements as f64 * if c < 2 { 16.0 } else { 8.0 })
                    .sum::<f64>();
                let linear = if slots == 1 {
                    total
                } else {
                    total - planned
                        + planned.min(
                            count * slots as f64
                                + (planned / slots as f64).max(traffic / (10 * slots) as f64),
                        )
                };
                expected_sum.set(expected_sum.get() + linear);
                0.0
            });
            assert_eq!(actual_sum.get(), expected_sum.get());
        }
    }
}

/// Purpose: modeled ownership ranges and slot shares match actual Split
/// leaves; flat job chunks are the uneven-boundary negative control.
#[test]
fn leaf_partition_matches_recursive_ownership_boundaries() {
    use core::ops::Range;
    struct Observe(usize);
    impl lanes::Work for Observe {
        type Job = (Range<usize>, usize);
        type Lane = Range<usize>;
        type Error = ();

        fn count(&self) -> usize {
            self.0
        }

        fn run(
            &self,
            _: usize,
            state: &mut Self::Job,
            lane: &mut Self::Lane,
            exec: lanes::Exec<'_>,
        ) -> Result<(), Self::Error> {
            *state = (lane.clone(), exec.budget());
            Ok(())
        }
    }

    for p in 1..=9 {
        let mut engine =
            tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(p).build().unwrap());
        for jobs in 1..=17 {
            for q in 1..=p {
                let mut observed = vec![(0..0, 0); jobs];
                crate::host_pool::lane_region(
                    &mut engine,
                    crate::host_pool::HostPoolSite::Replay,
                    |exec| {
                        lanes::run_native(
                            exec,
                            &Observe(jobs),
                            lanes::Split {
                                threads: q,
                                split: |left: &mut Range<usize>, cut: lanes::Cut| {
                                    let right = cut.job..left.end;
                                    left.end = cut.job;
                                    Ok(right)
                                },
                                tables: &mut lanes::SplitTables::default(),
                            },
                            &mut observed,
                            core::slice::from_mut(&mut (0..jobs)),
                        )
                        .unwrap()
                        .unwrap();
                    },
                )
                .unwrap();
                observed.dedup();
                let modeled = std::cell::RefCell::new(Vec::new());
                leaf_max(&[], 0, jobs, p, q, 0, &|range, slots, _| {
                    modeled.borrow_mut().push((range, slots));
                    0.0
                });
                assert_eq!(*modeled.borrow(), observed, "jobs={jobs}, q={q}, p={p}");
                if (jobs, q, p) == (7, 3, 8) {
                    assert_ne!(observed, [(0..3, 3), (3..6, 3), (6..7, 2)]);
                }
            }
        }
    }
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

/// Purpose: a pack leaf pays column work plus its actual cold-fill share;
/// warm scratch is the control without setup or fill traffic.
#[test]
fn pack_columns_and_cold_fill_share_add_their_prices() {
    let phase = compiled_jobs(&[uniform_job(1, 3, 1, false); 4]);
    let costs = [(1.0, 1.0, 1.0); CLASSES];
    let prices = Prices {
        bytes: 8.0,
        dispatch: &|_| 0.0,
        bandwidth: &|_| f64::INFINITY,
        admits: &|_, _| false,
    };
    assert_eq!(
        prefix_phase(&phase.prefix, 0, 4, &[], &costs, Some(8))(2, 4, &prices),
        16.0
    );
    assert_eq!(
        prefix_phase(&phase.prefix, 0, 4, &[], &costs, None)(2, 4, &prices),
        10.0
    );
    let tiny = std::cell::RefCell::new(Vec::new());
    leaf_max(&[], 0, 4, 4, 4, 1, &|_, _, fill| {
        tiny.borrow_mut().push(fill);
        0.0
    });
    assert_eq!(*tiny.borrow(), [0, 0, 0, 1]);
    // The split cuts the fill left to right: each leaf the floor of the
    // remainder over the leaves left, so the remainder goes to the last.
    let fills = std::cell::RefCell::new(Vec::new());
    leaf_max(&[], 0, 4, 4, 4, 10, &|_, _, fill| {
        fills.borrow_mut().push(fill);
        0.0
    });
    assert_eq!(*fills.borrow(), [2, 2, 3, 3]);
}

/// Purpose: fused member ranges pay setup once per role and range; the
/// per-member setup model is the control with a different total.
#[test]
fn member_ranges_price_setup_at_the_executed_width() {
    let phase = compiled_jobs(&[uniform_job(1, 2, 1, false)]);
    let costs = [(1.0, 1.0, 1.0); CLASSES];
    let prices = Prices {
        bytes: 8.0,
        dispatch: &|_| 0.0,
        bandwidth: &|_| f64::INFINITY,
        admits: &|_, _| false,
    };
    assert_eq!(member_phase(&phase, &costs, 4)(1, 4, &prices), 13.0);
    assert_eq!(member_phase(&phase, &costs, 4)(2, 4, &prices), 7.0);
    assert_ne!(member_phase(&phase, &costs, 4)(2, 4, &prices), 8.0);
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
            |widths, _| {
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

/// Purpose: an engine view priced no higher than its token never hides
/// a fork: over random phases and planned roles, whenever the cheaper of
/// two dispatch rows decides that nothing forks (every width one, no
/// gate widens), the dearer row decides the same widths and no fork
/// either. Both outcomes occur.
#[test]
fn a_cheaper_view_never_suppresses_a_fork() {
    use crate::kernel_adapter::sealed::GateKeys;
    let mut seed = 47u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed >> 33
    };
    let decide = |phases: &[Summary], constants: &Constants, budget, bound, ns| {
        let row = WidthCosts::flat(Duration::from_nanos(ns));
        let pricing = Place::Engine {
            budget,
            team: true,
            strategy: tenferro_cpu::CpuBatchStrategy::Auto,
            row: DispatchCosts::new(row, row, row),
        };
        let mut keys = GateKeys::default();
        keys.prepare(pricing, bound);
        let widths: Vec<_> = phases
            .iter()
            .map(|phase| {
                width::<f64, _>(
                    &pricing,
                    Some(constants),
                    phase.prefix.len(),
                    phase.working_set as u128,
                    phase.traffic as u128,
                    || phase.counts.map(|count| count.elements as f64),
                    |slots, elements| keys.admits(slots, elements),
                    |costs| fixed(phase, costs),
                )
            })
            .collect();
        let forks = widths.iter().any(|&width| width > 1) || widens(&pricing, &keys, true, bound);
        (widths, forks)
    };
    let mut seen = [false; 2];
    for _ in 0..256 {
        let mut constants = Constants::reference(HostClass::Generic);
        let scale = [1.0, 1e3, 1e6][next() as usize % 3];
        constants.item_dispatch = (0..=8).map(|_| (next() % 1000) as f64 * scale).collect();
        constants.plan_dispatch = (0..=8).map(|_| (next() % 1000) as f64 * scale).collect();
        constants.calibrated = true;
        let budget = next() as usize % 7 + 2;
        let mut bound = 0;
        let phases: Vec<_> = (0..next() as usize % 3 + 1)
            .map(|_| {
                let jobs: Vec<_> = (0..next() as usize % 8 + 1)
                    .map(|_| {
                        let items = next() % 3 + 1;
                        let elements = items * (next() % 100_000 + 1);
                        let job = uniform_job(items, elements / items, next() % 4, next() % 2 == 0);
                        if job.planned[0].items > 0 {
                            bound = bound.max((elements / items) as usize);
                        }
                        job
                    })
                    .collect();
                let mut phase = compiled_jobs(&jobs);
                phase.traffic = phase.counts.iter().map(|count| count.elements * 2).sum();
                phase.working_set = phase.traffic;
                phase
            })
            .collect();
        let view = next() % 20_000;
        let token = view + next() % 20_000;
        let (view_widths, view_forks) = decide(&phases, &constants, budget, bound, view);
        let (token_widths, token_forks) = decide(&phases, &constants, budget, bound, token);
        seen[usize::from(view_forks)] = true;
        if !view_forks {
            assert!(!token_forks, "view {view} ns, token {token} ns");
            assert_eq!(view_widths, token_widths);
        }
    }
    assert_eq!(seen, [true, true]);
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
                        |_, _| false,
                        |_| -> fn(usize, usize, &Prices<'_>) -> f64 { panic!("cost preparation") }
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
            let counts = summary
                .push(
                    0,
                    crate::movement_counts::Point {
                        runs: count,
                        elements: count,
                    },
                )
                .unwrap();
            summary
                .record_job(&[
                    counts,
                    Counts::default(),
                    Counts::default(),
                    Counts::default(),
                ])
                .unwrap();
        }
        summary.finish().unwrap();
        let phase = super::fixed(&summary, &[(1.0, 1.0, 1.0); CLASSES]);
        let prices = Prices {
            bytes: 8.0,
            dispatch: &|_| 1.0,
            bandwidth: &|_| f64::INFINITY,
            admits: &|_, _| false,
        };
        assert!(phase(1, 4, &prices).is_finite());
        assert!((1..=4).contains(&choose(
            4,
            2,
            0.0,
            |q| phase(q, 4, &prices),
            |_| 1.0,
            |_| f64::INFINITY
        )));
        assert!(job_range(&summary.prefix, 1..2).counts[0].elements > 0);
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
        3 * constants.reserved_entries * std::mem::size_of::<f64>()
    );
    constants.bandwidth = Vec::with_capacity(3 * constants.reserved_entries);
    constants.item_dispatch = Vec::with_capacity(2 * constants.reserved_entries);
    constants.plan_dispatch = Vec::with_capacity(2 * constants.reserved_entries);
    assert_eq!(
        constants.retained_bytes(),
        (constants.bandwidth.capacity()
            + constants.item_dispatch.capacity()
            + constants.plan_dispatch.capacity())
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
    assert!(movement_calibration_settled(&mut engine));
}

/// Purpose: an entry stops calibrating after its attempts and stays
/// uncalibrated until trimmed; the fresh entry after a trim calibrates
/// again.
#[test]
fn calibration_attempts_are_bounded_until_trim() {
    let mut engine =
        tenferro_cpu::CpuEngine::new(tenferro_cpu::Pool::builder().threads(2).build().unwrap());
    let calls = Cell::new(0);
    let failing_region = |engine: &mut tenferro_cpu::CpuEngine| {
        region_with(
            engine,
            |_, _| {
                calls.set(calls.get() + 1);
                false
            },
            |entry| {
                entry.enter(true, |_, constants| {
                    assert!(!constants.unwrap().calibrated);
                    Ok(())
                })
            },
        )
        .unwrap();
    };
    for _ in 0..CALIBRATION_ATTEMPTS {
        assert!(!movement_calibration_settled(&mut engine));
        failing_region(&mut engine);
    }
    assert!(movement_calibration_settled(&mut engine));
    failing_region(&mut engine);
    assert_eq!(calls.get(), CALIBRATION_ATTEMPTS);
    symtn_dense::engine_slot::clear(&mut engine);
    failing_region(&mut engine);
    assert_eq!(calls.get(), CALIBRATION_ATTEMPTS + 1);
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

/// Purpose: every leaf share a candidate split gives (the shares whose
/// D_plan the model reads) is a measured share; a share no split gives
/// is the control that is not measured.
#[test]
fn measured_leaf_shares_cover_every_candidate_split() {
    for budget in 2..=97 {
        for q in core::iter::once(1).chain(dispatch_ladder(budget)) {
            leaf_max(&[], 0, budget, budget, q, 0, &|_, slots, _| {
                assert!(
                    slots < 2 || leaf_share(budget, slots),
                    "p={budget}, q={q}, s={slots}"
                );
                0.0
            });
        }
    }
    assert!(!leaf_share(96, 5));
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
/// `D_item` and `D_plan` of 250 ns at every width.
fn profile_with_movement(budget: usize) -> machine_profile::MachineProfile {
    let constants = machine_profile::MovementEntry {
        a: [9.0, 9.0],
        run: [[1.0; 3]; 2],
        element: [[0.1; 3]; 2],
        bandwidth: vec![4.0; budget + 1],
        bandwidth_bytes: 8_388_608.0,
        item_dispatch: vec![250.0; budget + 1],
        plan_dispatch: vec![250.0; budget + 1],
    };
    let mut entry = machine_profile::Entry {
        table: machine_profile::MOVEMENT_TABLE.to_string(),
        model: machine_profile::MOVEMENT_MODEL,
        key: machine_profile::cpu_key(budget)
            .into_iter()
            .map(|(name, value)| (name.to_string(), value))
            .collect(),
        values: Vec::new(),
    };
    entry.values = constants.values();
    let mut profile = machine_profile::MachineProfile::default();
    profile.insert(entry);
    profile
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
