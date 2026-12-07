//! Every width decision of the movement model and the strided copy gates on
//! a fixed fixture set, as `probe::decisions` logs it at each decision exit:
//! the movement width (`width`), the replay's planned-role fan-out
//! (`Pricing::widens`), the vector region's fork (`host_pool::vector_forks`),
//! the leaf gate (`LeafGate::widens`), the call's gate keys
//! (`GateKeys::{admits, widens}`), the vector kernels' width
//! (`host_vector::width`) and plan retention (`RoleKind::is_planned`).
//!
//! Purpose: a change to the cost plumbing that claims to keep every
//! decision proves it here. The movement widths on pinned rows, test
//! constants and a pinned admission are compared with the committed
//! `cost_decisions.golden`; this is a regression record, not a
//! correctness oracle. Rewrite it with `SYMTN_BLESS_DECISIONS=1` only in a
//! change that means to alter a decision. Every strided copy decision reads
//! strided's host-detected copy rate, so those are logged by the ignored
//! `host_decisions` instead, which a change compares between its base and
//! head on one host.
//!
//! Dispatch rows are injected through the pool builder
//! (`Pool::builder().dispatch_costs(..)`, no multi-node term) or, for an
//! engine view, as the row itself, so every width is priced from the row
//! given here whatever the host.

use super::tests::{compiled_jobs, uniform_job};
use super::*;
use crate::host_pool::{lane_region, HostPoolSite};
use crate::kernel_adapter::sealed::{GateKeys, LeafGate};
use num_complex::Complex64;
use tenferro_cpu::threadteam::{DispatchCosts, WidthCosts};
use tenferro_cpu::{CpuBatchPolicy, CpuBatchStrategy, CpuEngine};

const BUDGETS: [usize; 10] = [1, 2, 3, 4, 6, 8, 12, 16, 48, 64];

fn rows() -> [(&'static str, DispatchCosts); 3] {
    let flat = WidthCosts::flat(Duration::from_nanos(1000));
    [
        ("flat-1us", DispatchCosts::new(flat, flat, flat)),
        (
            "x86_64-avx512",
            DispatchCosts::for_class(HostClass::X86_64Avx512),
        ),
        (
            "aarch64-apple",
            DispatchCosts::for_class(HostClass::Aarch64Apple),
        ),
    ]
}

fn engine(threads: usize, row: DispatchCosts, strategy: CpuBatchStrategy) -> CpuEngine {
    let pool = tenferro_cpu::Pool::builder()
        .threads(threads)
        .dispatch_costs(row)
        .build()
        .unwrap();
    CpuEngine::new(pool).with_batch_policy(CpuBatchPolicy::new(strategy))
}

/// The pricing an engine of `budget` slots and a team has before any token.
fn engine_view(budget: usize, row: DispatchCosts) -> Pricing<'static> {
    Pricing {
        budget,
        carries_team: true,
        strategy: CpuBatchStrategy::Auto,
        row: CostRow::Engine(row),
    }
}

/// The reference constants, calibrated with D_item = D_plan = `ns` at
/// every width, or uncalibrated.
fn constants(budget: usize, ns: Option<f64>) -> Constants {
    let mut constants = Constants::reference(HostClass::X86_64Avx512);
    let ns = ns.unwrap_or(f64::NAN);
    constants.bandwidth = vec![f64::INFINITY; budget + 1];
    constants.item_dispatch = vec![ns; budget + 1];
    constants.plan_dispatch = vec![ns; budget + 1];
    constants.calibrated = ns.is_finite();
    constants
}

/// Phases of jobs `(items, elements per item, runs per item, planned)`:
/// many small jobs (U(1)-like), a few skewed ones (SU(2)-like), one
/// dominant job, and planned roles of growing size.
fn phases() -> Vec<(&'static str, Summary)> {
    let phase = |jobs: &[(u64, u64, u64, bool)]| {
        let jobs: Vec<_> = jobs
            .iter()
            .map(|&(items, elements, runs, planned)| uniform_job(items, elements, runs, planned))
            .collect();
        let mut phase = compiled_jobs(&jobs);
        phase.traffic = phase.counts.iter().map(|count| count.elements * 2).sum();
        phase.working_set = phase.traffic;
        phase
    };
    vec![
        ("many-small", phase(&[(2, 64, 1, false); 32])),
        (
            "few-skewed",
            phase(&[
                (1, 400_000, 4, true),
                (2, 30_000, 2, true),
                (4, 500, 1, false),
                (8, 64, 1, false),
            ]),
        ),
        ("one-dominant", {
            let mut jobs = [(1, 256, 1, false); 8];
            jobs[5] = (1, 4_000_000, 8, true);
            phase(&jobs)
        }),
        (
            "planned",
            phase(&[1, 4, 9, 4, 1].map(|items| (items, 24_000, 0, true))),
        ),
    ]
}

/// One phase's chunk width and its member width over four members, under
/// `admits`.
fn phase_widths(
    pricing: &Pricing<'_>,
    constants: Option<&Constants>,
    phase: &Summary,
    admits: impl Fn(usize, usize) -> bool + Copy,
) {
    width::<f64, _>(
        pricing,
        constants,
        phase.prefix.len(),
        phase.working_set as u128,
        phase.traffic as u128,
        || phase.counts.map(|count| count.elements as f64),
        admits,
        |costs| fixed(phase, costs),
    );
    let members = 4;
    width::<Complex64, _>(
        pricing,
        constants,
        members,
        phase.working_set as u128 * members as u128,
        phase.traffic as u128 * members as u128,
        || {
            phase
                .counts
                .map(|count| count.elements as f64 * members as f64)
        },
        |_, _| false,
        |costs| member_phase(phase, costs, members),
    );
}

/// The decisions whose every input is pinned.
fn pinned_decisions() -> Vec<String> {
    let admits = |slots: usize, elements: usize| elements >= 4096 * slots;
    let mut log = Vec::new();
    for (name, phase) in phases() {
        for (row_name, row) in rows() {
            for budget in BUDGETS {
                for ns in [Some(500.0), Some(20_000.0), None] {
                    let constants = constants(budget, ns);
                    let view = engine_view(budget, row);
                    let ((), lines) = crate::probe::decisions(|| {
                        phase_widths(&view, Some(&constants), &phase, admits)
                    });
                    log.push(format!(
                        "# {name} view row={row_name} budget={budget} dispatch={ns:?}"
                    ));
                    log.extend(lines);
                }
                for strategy in [CpuBatchStrategy::Auto, CpuBatchStrategy::Outer] {
                    let constants = constants(budget, Some(500.0));
                    let mut engine = engine(budget, row, strategy);
                    let ((), lines) = crate::probe::decisions(|| {
                        lane_region(&mut engine, HostPoolSite::Replay, |exec| {
                            phase_widths(&Pricing::token(&exec), Some(&constants), &phase, admits)
                        })
                        .unwrap()
                    });
                    log.push(format!(
                        "# {name} token row={row_name} budget={budget} {strategy:?}"
                    ));
                    log.extend(lines);
                }
            }
        }
    }
    log
}

/// Purpose: every pinned-input decision equals the recorded one.
#[test]
fn pinned_decisions_match_the_golden() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/transform_replay/movement_width/cost_decisions.golden"
    );
    let actual = pinned_decisions().join("\n") + "\n";
    if std::env::var_os("SYMTN_BLESS_DECISIONS").is_some() {
        std::fs::write(path, &actual).unwrap();
        return;
    }
    let golden = std::fs::read_to_string(path).unwrap();
    for (line, (got, want)) in actual.lines().zip(golden.lines()).enumerate() {
        assert_eq!(got, want, "decision line {}", line + 1);
    }
    assert_eq!(actual.lines().count(), golden.lines().count());
}

/// Copy sizes: zero, one, and every power of two up to 2^24.
fn copy_sizes() -> impl Iterator<Item = usize> {
    [0].into_iter().chain((0..=24).map(|k| 1 << k))
}

/// The decisions that read strided's host-detected copy rate. Printed one
/// per line after `@decision ` for `reviews/symtn-2637/decision-diff.sh`.
#[test]
#[ignore = "host-detected rates: compared between base and head on one host"]
fn host_decisions() {
    let mut log = Vec::new();
    for (row_name, row) in rows() {
        for budget in BUDGETS {
            let mut engine = engine(budget, row, CpuBatchStrategy::Auto);
            let bound = 1 << 24;
            let ((), lines) = crate::probe::decisions(|| {
                for elements in copy_sizes() {
                    crate::host_pool::vector_region(&mut engine, elements, |_| ()).unwrap();
                }
                lane_region(&mut engine, HostPoolSite::Strided, |exec| {
                    let mut token = exec.into_token();
                    let mut gate = LeafGate::new(bound);
                    for elements in copy_sizes() {
                        gate.widens(&token, elements);
                    }
                    for elements in copy_sizes() {
                        crate::host_vector::reduce_chunks(elements, token.reborrow(), |_| ())
                            .unwrap();
                    }
                })
                .unwrap();
                let view = engine_view(budget, row);
                let mut keys = GateKeys::default();
                view.prepare_keys(&mut keys, bound);
                for slots in BUDGETS.into_iter().filter(|&s| s <= budget) {
                    for elements in copy_sizes() {
                        keys.admits(slots, elements);
                    }
                }
                view.widens(&keys, true, bound);
                let constants = constants(budget, Some(500.0));
                for (_, phase) in phases() {
                    phase_widths(&view, Some(&constants), &phase, |slots, elements| {
                        keys.admits(slots, elements)
                    });
                }
            });
            log.push(format!("# copy row={row_name} budget={budget}"));
            log.extend(lines);
        }
    }
    let ((), lines) = crate::probe::decisions(|| {
        for k in [0, 1, 4, 8, 12, 16, 20] {
            let (rows, cols) = (1usize << (k / 2), 1usize << (k - k / 2));
            let structure =
                symtn_core::BlockStructure::packed_column_major(2, [vec![rows, cols]]).unwrap();
            crate::transform_structure::TreeTransformStructure::compile_structures(
                &structure,
                &structure,
                &[crate::TreeTransformBlockSpec::single(0, 0, 1.0)],
            )
            .unwrap();
        }
    });
    log.push("# plan retention".to_string());
    log.extend(lines);
    for line in log {
        println!("@decision {line}");
    }
}
