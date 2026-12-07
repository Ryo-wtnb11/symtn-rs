//! Host parallel regions on the caller's engine.
//!
//! Every numerical entry receives the caller's `engine: &mut dyn Engine`.
//! A backend-free Host region (plan compile, strided kernels) takes that
//! engine's placement token through [`region`]; a fan-out of independent
//! jobs places and runs them on `symtn_dense::lanes`, and leaf kernels take
//! a token argument and pass it to strided, whose own cost rule decides
//! whether to fan out. symtn keeps no
//! engine, pool or token anywhere: the token lives only inside [`region`]'s
//! callback, so a region cannot call the dense backend on the same engine,
//! and the next dense call can borrow the engine again once it returns.
//!
//! A CPU engine supplies its team's token (a one-thread engine a serial
//! one). Without a compiled CPU provider there is no CPU engine type, so
//! regions run on a serial token. A CUDA engine has no Host pool: the Host
//! structural metadata a device operation prepares
//! ([`HostPoolSite::PlanCompile`]) runs inline on an explicit serial token,
//! and its payload work stays on the device. Every other site moves Host
//! payload and refuses a CUDA engine, as it refuses any other engine, with a
//! typed error before the region runs.

#[cfg(any(test, feature = "testing"))]
use std::cell::{Cell, RefCell};

pub use strided_kernel::Exec;
use symtn_dense::{DenseError, Engine};

use crate::OperationError;

/// Runs `op` with the placement token of the caller's CPU engine. `op` must
/// not call the dense backend; it returns before the engine is used again.
#[doc(hidden)]
pub fn region<R>(
    engine: &mut dyn Engine,
    site: HostPoolSite,
    op: impl FnOnce(Exec<'_>) -> R,
) -> Result<R, OperationError> {
    #[cfg(feature = "tenferro")]
    {
        enter(engine, site, false, |exec| op(exec.into_token()))
    }
    #[cfg(not(feature = "tenferro"))]
    {
        let _ = engine;
        observe(site, 1);
        Ok(op(Exec::serial()))
    }
}

/// [`region`] with the engine's whole execution context (its token,
/// workspace and batch policy), which the lane runner places by.
///
/// The context is the engine's guarded entry (`CpuEngine::with_exec`): a
/// panic in `op`, including one a fork joined and resumed, marks the engine
/// broken before it unwinds, and a broken engine refuses every later entry.
///
/// Why [`region`] keeps the unguarded borrow: the guarded entry's retention
/// check locks the engine's workspace arena, and on Apple targets that std
/// mutex allocates on its first lock, which every fresh engine's first Host
/// phase would then pay.
#[cfg(feature = "tenferro")]
#[doc(hidden)]
pub fn lane_region<R>(
    engine: &mut dyn Engine,
    site: HostPoolSite,
    op: impl FnOnce(symtn_dense::lanes::Exec<'_>) -> R,
) -> Result<R, OperationError> {
    enter(engine, site, true, op)
}

/// The engine's execution context for `op`, through its guarded entry when
/// `guarded`.
#[cfg(feature = "tenferro")]
fn enter<R>(
    engine: &mut dyn Engine,
    site: HostPoolSite,
    guarded: bool,
    op: impl FnOnce(symtn_dense::lanes::Exec<'_>) -> R,
) -> Result<R, OperationError> {
    let mut op = Some(op);
    let ran = tenferro_cpu::with_cpu_engine(engine, |cpu| {
        enter_cpu(cpu, site, guarded, |exec| {
            op.take().expect("region body runs once")(exec)
        })
    });
    match ran {
        Some(result) => result,
        // Why only plan compilation: the other sites move Host payload,
        // which a CUDA engine does not execute.
        #[cfg(feature = "cuda")]
        None if site == HostPoolSite::PlanCompile && is_cuda_engine(engine) => {
            observe(site, 1);
            Ok(op.take().expect("region body runs once")(
                symtn_dense::lanes::Exec::serial(),
            ))
        }
        None => Err(not_a_cpu_engine()),
    }
}

/// Enter an already identified CPU engine without probing its type again.
#[cfg(feature = "tenferro")]
pub(crate) fn enter_cpu<R>(
    cpu: &mut tenferro_cpu::CpuEngine,
    site: HostPoolSite,
    guarded: bool,
    op: impl FnOnce(symtn_dense::lanes::Exec<'_>) -> R,
) -> Result<R, OperationError> {
    let mut op = Some(op);
    let mut run = |exec: symtn_dense::lanes::Exec<'_>| {
        observe(site, exec.budget());
        op.take().expect("region body runs once")(exec)
    };
    if guarded {
        cpu.with_exec(|exec| run(exec.reborrow()))
    } else {
        cpu.exec().map(&mut run)
    }
    .map_err(host_region_error)
}

/// [`lane_region`] at width one without a token: the engine's guarded entry
/// (`CpuEngine::with_guard`), so a panic in `op` still breaks the engine and
/// retained scratch is still bounded, but `op` gets a serial context with
/// the engine's workspace and batch policy and reserves none of its workers.
/// For a phase whose decision already fixes width one, or whose kernels
/// never fork. Refuses what [`lane_region`] refuses at a payload site.
#[cfg(feature = "tenferro")]
pub(crate) fn serial_lane_region<R>(
    engine: &mut dyn Engine,
    op: impl FnOnce(symtn_dense::lanes::Exec<'_>) -> R,
) -> Result<R, OperationError> {
    tenferro_cpu::with_cpu_engine(engine, |cpu| serial_lane_region_cpu(cpu, op))
        .unwrap_or_else(|| Err(not_a_cpu_engine()))
}

/// [`serial_lane_region`] on an already identified CPU engine.
#[cfg(feature = "tenferro")]
pub(crate) fn serial_lane_region_cpu<R>(
    cpu: &mut tenferro_cpu::CpuEngine,
    op: impl FnOnce(symtn_dense::lanes::Exec<'_>) -> R,
) -> Result<R, OperationError> {
    cpu.with_guard(|ctx| {
        op(
            symtn_dense::lanes::Exec::serial_with_workspace(ctx.workspace())
                .with_batch_policy(ctx.batch_policy()),
        )
    })
    .map_err(host_region_error)
}

/// [`region`] for a flat vector operation over `elements` payload elements
/// on an engine the caller has admitted: the token is minted only when
/// strided's flat `Copy` rule forks that many elements at some width of the
/// engine's team, decided before any token exists from the engine's dispatch
/// costs. Otherwise `op` runs on a serial token and the engine keeps every
/// worker.
///
/// Why the engine's construction-time costs: they are what a token prices
/// with on a default (single-node, uncalibrated) row. A pool built with a
/// multi-node term, or calibrated after the engine was built, prices its
/// tokens differently; the result is then unchanged, but a minted token may
/// not fork, or a call that would fork stays serial.
#[doc(hidden)]
pub fn vector_region<R>(
    engine: &mut dyn Engine,
    elements: usize,
    op: impl FnOnce(Exec<'_>) -> R,
) -> Result<R, OperationError> {
    if vector_forks(engine, elements) {
        region(engine, HostPoolSite::Strided, op)
    } else {
        Ok(op(Exec::serial()))
    }
}

/// Whether [`vector_region`] mints: `min(width, elements) >= 2` under the
/// team row, after the O(1) rejection against its cheapest section.
fn vector_forks(engine: &mut dyn Engine, elements: usize) -> bool {
    #[cfg(feature = "tenferro")]
    {
        use symtn_dense::cost::{CostModel, Place};
        let forks = tenferro_cpu::with_cpu_engine(engine, |cpu| {
            // Why ahead of the model: an engine that cannot fork answers
            // without copying its dispatch row into a place.
            if elements < 2 || cpu.num_threads() < 2 || !cpu.has_team() {
                return false;
            }
            let place = Place::engine(cpu);
            crate::kernel_adapter::StridedCopy::new(elements).grant(place, place.budget())[0]
                .min(elements)
                >= 2
        })
        .unwrap_or(false);
        #[cfg(test)]
        crate::probe::decision(|| format!("vector_forks elements={elements} forks={forks}"));
        forks
    }
    #[cfg(not(feature = "tenferro"))]
    {
        let _ = (engine, elements);
        false
    }
}

/// Refuses `engine` exactly as a Host region does, without taking its token:
/// the admission of an entry whose arithmetic needs no token.
#[doc(hidden)]
pub fn admit(engine: &mut dyn Engine) -> Result<(), OperationError> {
    #[cfg(feature = "tenferro")]
    {
        // Why `exec()` only when broken: it refuses before it mints, so the
        // error is the region's own, and an `Err` holds no token.
        match tenferro_cpu::with_cpu_engine(engine, |cpu| {
            if cpu.is_broken() {
                cpu.exec().map(drop)
            } else {
                Ok(())
            }
        }) {
            Some(result) => result.map_err(host_region_error),
            None => Err(not_a_cpu_engine()),
        }
    }
    #[cfg(not(feature = "tenferro"))]
    {
        let _ = engine;
        Ok(())
    }
}

#[cfg(feature = "tenferro")]
fn host_region_error(err: impl std::fmt::Display) -> OperationError {
    OperationError::Dense(DenseError::Backend {
        backend: symtn_dense::DenseBackend::Tenferro,
        op: "host_region",
        message: err.to_string(),
    })
}

#[cfg(feature = "tenferro")]
fn not_a_cpu_engine() -> OperationError {
    OperationError::Dense(DenseError::Unsupported {
        op: "host_region",
        message: "a Host region needs the caller's CPU engine".to_string(),
    })
}

/// Whether `engine` is a CUDA engine, whose Host structural work runs on a
/// serial token. Recognition only: the context is dropped unused.
#[cfg(feature = "cuda")]
fn is_cuda_engine(engine: &mut dyn Engine) -> bool {
    symtn_dense::CudaDenseContext::new(engine).is_ok()
}

/// [`region`] for a fallible Host phase between dense calls (pack, scatter,
/// strided block moves): one token for the phase, its error flattened.
#[doc(hidden)]
pub fn with_exec<R>(
    engine: &mut dyn Engine,
    op: impl FnOnce(Exec<'_>) -> Result<R, OperationError>,
) -> Result<R, OperationError> {
    region(engine, HostPoolSite::Strided, op)?
}

/// Worker count of the caller's CPU engine (one for a serial engine or a
/// build without a CPU provider); a degree cap for scratch sizing.
pub fn threads(engine: &mut dyn Engine) -> usize {
    #[cfg(feature = "tenferro")]
    {
        tenferro_cpu::with_cpu_engine(engine, |cpu| cpu.num_threads())
            .unwrap_or(1)
            .max(1)
    }
    #[cfg(not(feature = "tenferro"))]
    {
        let _ = engine;
        1
    }
}

/// The caller's CPU engine's batch policy, read without entering it; the
/// default (`Auto`) for an engine that is not a CPU engine.
#[cfg(feature = "tenferro")]
pub(crate) fn batch_policy(engine: &mut dyn Engine) -> tenferro_cpu::CpuBatchPolicy {
    tenferro_cpu::with_cpu_engine(engine, |cpu| cpu.batch_policy()).unwrap_or_default()
}

/// Where a Host region observation was taken.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HostPoolSite {
    Replay,
    PlanCompile,
    Strided,
}

/// One observation of the token a Host region ran with.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct HostPoolObservation {
    pub site: HostPoolSite,
    /// Budget of the token the region ran with: the caller engine's width.
    pub token_budget: usize,
}

// Why per thread: a region is entered on its caller's thread, so a test
// observes exactly its own regions while other tests run beside it.
#[cfg(any(test, feature = "testing"))]
std::thread_local! {
    static OBSERVING: Cell<bool> = const { Cell::new(false) };
    static OBSERVATIONS: RefCell<Vec<HostPoolObservation>> = const { RefCell::new(Vec::new()) };
}

/// Test hook: starts or stops recording the [`HostPoolObservation`]s of the
/// regions this thread enters. Off by default. Only test builds
/// (`cfg(test)` or the `testing` feature) record; others compile the sites
/// to nothing.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub fn observe_host_pools(enabled: bool) {
    OBSERVING.with(|observing| observing.set(enabled));
}

/// Test hook: drains this thread's recorded observations.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub fn take_host_pool_observations() -> Vec<HostPoolObservation> {
    OBSERVATIONS.with(|observations| observations.take())
}

#[cfg(not(any(test, feature = "testing")))]
#[inline(always)]
fn observe(_site: HostPoolSite, _budget: usize) {}

#[cfg(any(test, feature = "testing"))]
fn observe(site: HostPoolSite, token_budget: usize) {
    if OBSERVING.with(Cell::get) {
        OBSERVATIONS.with(|observations| {
            observations
                .borrow_mut()
                .push(HostPoolObservation { site, token_budget })
        });
    }
}

/// Test support: a caller-owned CPU engine of `threads` workers.
#[cfg(all(any(test, feature = "testing"), feature = "tenferro"))]
#[doc(hidden)]
pub struct TestPool(tenferro_cpu::CpuEngine);

#[cfg(all(any(test, feature = "testing"), feature = "tenferro"))]
#[doc(hidden)]
pub fn test_pool(threads: usize) -> TestPool {
    TestPool(test_engine(threads))
}

/// Test support: a CPU engine of `threads` workers (serial at one).
#[cfg(all(any(test, feature = "testing"), feature = "tenferro"))]
#[doc(hidden)]
pub fn test_engine(threads: usize) -> tenferro_cpu::CpuEngine {
    if threads <= 1 {
        tenferro_cpu::CpuEngine::serial()
    } else {
        tenferro_cpu::CpuEngine::new(
            tenferro_cpu::Pool::builder()
                .threads(threads)
                .build()
                .expect("test pool"),
        )
    }
}

/// Test support: a `threads`-worker engine whose pool declares zero dispatch
/// cost, so its own cost rule admits every parallel section and small
/// fixtures take the parallel replay (serial at one). Every worker has run a
/// job before the engine takes the pool, so no worker start-up (its job
/// queues, its epoch registration) lands in a later allocation window; the
/// broadcast of `tests/support/started_pool.rs`, which this library cannot
/// include.
#[cfg(all(any(test, feature = "testing"), feature = "tenferro"))]
#[doc(hidden)]
pub fn eager_test_engine(threads: usize) -> tenferro_cpu::CpuEngine {
    use tenferro_cpu::threadteam::{DispatchCosts, Exec, WidthCosts};
    if threads <= 1 {
        return tenferro_cpu::CpuEngine::serial();
    }
    let free = WidthCosts::flat(std::time::Duration::ZERO);
    let pool = tenferro_cpu::Pool::builder()
        .threads(threads)
        .dispatch_costs(DispatchCosts::new(free, free, free))
        .build()
        .expect("test pool");
    // A plain token, not a team: it reaches every pool worker.
    Exec::new(&pool, threads)
        .expect("test pool token")
        .broadcast(|_| {})
        .expect("a plain thread broadcasts on a root token");
    tenferro_cpu::CpuEngine::new(pool)
}

/// Test support: [`eager_test_engine`] as a [`TestPool`].
#[cfg(all(any(test, feature = "testing"), feature = "tenferro"))]
#[doc(hidden)]
pub fn eager_test_pool(threads: usize) -> TestPool {
    TestPool(eager_test_engine(threads))
}

#[cfg(all(any(test, feature = "testing"), feature = "tenferro"))]
impl TestPool {
    /// Runs `op` with this engine.
    pub fn install<R>(&mut self, op: impl FnOnce(&mut dyn Engine) -> R) -> R {
        op(&mut self.0)
    }

    /// Runs `op` with this engine's whole token.
    pub fn with_exec<R>(&mut self, op: impl FnOnce(Exec<'_>) -> R) -> R {
        region(&mut self.0, HostPoolSite::Replay, op).expect("test engine token")
    }
}

#[cfg(all(test, feature = "tenferro"))]
mod tests {
    use super::*;

    fn refused_as_foreign(result: Result<(), OperationError>) -> bool {
        matches!(
            result,
            Err(OperationError::Dense(DenseError::Unsupported {
                op: "host_region",
                ..
            }))
        )
    }

    /// The token-free guarded entry keeps the guard: a panic inside it marks
    /// the engine broken, and the broken engine refuses the next entry.
    #[test]
    fn serial_lane_region_panic_breaks_the_engine() {
        let mut engine = test_engine(2);
        let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            serial_lane_region(&mut engine, |_| panic!("a failing serial phase"))
        }));
        assert!(unwind.is_err());
        assert!(engine.is_broken());
        assert!(matches!(
            serial_lane_region(&mut engine, |_| ()),
            Err(OperationError::Dense(DenseError::Backend {
                op: "host_region",
                ..
            }))
        ));
    }

    /// An engine that is not a CPU engine (a `with_lanes` lane engine) is
    /// refused by the token-free entry exactly as by `lane_region`.
    #[test]
    fn serial_lane_region_refuses_a_foreign_engine_as_lane_region_does() {
        let mut engine = test_engine(2);
        let mut pools = [tenferro_cpu::linalg_interop::BufferPool::new()];
        let refused = engine
            .with_lanes(&[1], &mut pools, |_, lane| {
                (
                    refused_as_foreign(serial_lane_region(lane, |_| ())),
                    refused_as_foreign(lane_region(lane, HostPoolSite::Replay, |_| ())),
                )
            })
            .unwrap();
        assert_eq!(refused, vec![(true, true)]);
    }
}
