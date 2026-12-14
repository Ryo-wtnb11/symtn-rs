//! The orchestrator on a Host + Host group: two CPU engines, one part on the
//! calling thread and one on a scoped thread.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};
use symtn_dense::CpuEngine;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Label {
    Local,
    Spawned,
}

fn invalid(what: &str) -> Error {
    Error::InvalidArgument(what.into())
}

/// Runs one stage on the Host + Host group with inputs `1` (local) and `2`
/// (spawned).
fn stage<T: Send>(
    body: impl Fn(Label, u32, &mut dyn Engine) -> Result<T, Fault> + Sync,
) -> Result<Vec<(Label, T)>, Error> {
    let (mut local, mut spawned) = (CpuEngine::serial(), CpuEngine::serial());
    run_stage(
        StageEngines::Split {
            local: (Label::Local, &mut local),
            others: vec![(Label::Spawned, &mut spawned)],
        },
        vec![(Label::Spawned, 2), (Label::Local, 1)],
        body,
    )
}

#[test]
fn a_stage_returns_every_part_in_label_order_with_spawned_parts_off_the_calling_thread() {
    let caller = std::thread::current().id();
    let results =
        stage(|_, input, _| Ok((input * 10, std::thread::current().id() == caller))).unwrap();
    assert_eq!(
        results,
        [(Label::Local, (10, true)), (Label::Spawned, (20, false))]
    );
}

#[test]
fn the_first_fault_by_phase_then_region_wins_across_parts() {
    let faulting = |local: (u8, usize), spawned: (u8, usize)| {
        stage(move |label, _, _| -> Result<(), Fault> {
            let ((phase, region), name) = match label {
                Label::Local => (local, "local"),
                Label::Spawned => (spawned, "spawned"),
            };
            Err(Fault::new(phase, region, invalid(name)))
        })
        .unwrap_err()
    };
    assert_eq!(faulting((0, 5), (0, 2)), invalid("spawned"));
    assert_eq!(faulting((0, 5), (1, 2)), invalid("local"));
}

#[test]
fn a_faulting_part_returns_no_result_of_any_part() {
    let completed = AtomicBool::new(false);
    let error = stage(|label, _, _| match label {
        Label::Spawned => Err(Fault::new(0, 3, invalid("spawned"))),
        Label::Local => {
            completed.store(true, Ordering::SeqCst);
            Ok(1)
        }
    })
    .unwrap_err();
    // The other part ran to completion; its result is still withheld.
    assert!(completed.load(Ordering::SeqCst));
    assert_eq!(error, invalid("spawned"));
}

#[test]
fn a_spawned_part_counters_reach_the_caller_also_when_it_faults() {
    // A part's device work counts on its own thread; the stand-in here is
    // a known delta recorded there.
    let delta = CudaTransferStats {
        h2d_calls: 1,
        h2d_bytes: 64,
        copy_calls: 2,
        ..Default::default()
    };
    for fault in [false, true] {
        symtn_dense::reset_cuda_transfer_stats();
        let _ = stage(|label, _, _| {
            if label == Label::Spawned {
                merge_cuda_transfer_stats(delta);
                if fault {
                    return Err(Fault::new(0, 0, invalid("spawned")));
                }
            }
            Ok(())
        });
        assert_eq!(cuda_transfer_stats(), delta);
    }
}

#[test]
fn a_shared_engine_runs_every_part_on_the_calling_thread() {
    let caller = std::thread::current().id();
    let mut engine = CpuEngine::serial();
    let results = run_stage::<_, _, _, CpuEngine>(
        StageEngines::Shared(&mut engine),
        vec![(Label::Spawned, 2), (Label::Local, 1)],
        |_, input, _| Ok((input, std::thread::current().id() == caller)),
    )
    .unwrap();
    assert_eq!(
        results,
        [(Label::Local, (1, true)), (Label::Spawned, (2, true))]
    );
}

#[test]
fn a_lone_part_runs_on_the_calling_thread() {
    let caller = std::thread::current().id();
    let (mut local, mut spawned) = (CpuEngine::serial(), CpuEngine::serial());
    let results = run_stage(
        StageEngines::Split {
            local: (Label::Local, &mut local),
            others: vec![(Label::Spawned, &mut spawned)],
        },
        vec![(Label::Spawned, 2)],
        |_, input, _| Ok((input, std::thread::current().id() == caller)),
    )
    .unwrap();
    assert_eq!(results, [(Label::Spawned, (2, true))]);
}
