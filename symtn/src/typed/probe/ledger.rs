use std::cell::RefCell;

/// One observed occurrence in facade execution. Each fact has one event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Event {
    /// A multiplicity-free contraction or composition entered the tensor
    /// contract seam.
    ContractSeamCall,
    /// A multiplicity-free contraction or composition probed the resident
    /// route cache.
    ContractRouteProbe,
    /// A multiplicity-free contraction or composition found no resident
    /// route for its destination, so it stages and plans one.
    ContractRoutePlanned,
    /// A checked Generic contraction or composition staged its request.
    CheckedContractStaged,
    /// A multiplicity-free transform onto an existing space found no proved
    /// transformer, so it stages the operation.
    #[cfg(feature = "autodiff")]
    TreeTransformStaged,
    /// A recorded trace's executor found no resident compiled trace, so it
    /// stages the trace against its recorded space.
    #[cfg(feature = "autodiff")]
    TraceStaged,
    /// A multiplicity-free coefficient lane was resolved from an execution
    /// context.
    LaneLookup,
    /// A multiplicity-free tree transform entered its seam.
    TreeTransformSeamCall,
    /// A checked tensor product published its destination.
    TensorProductCommit,
    /// A dense executor lease was taken.
    DenseLease,
    /// A Host contraction replayed a `copyC` route (contract into a
    /// temporary, then one transform into the destination).
    CopyCReplay,
    /// A lazy adjoint's payload was written out as an owned payload.
    AdjointMaterialization,
    /// A compact diagonal payload was densified for one operation.
    DiagonalMaterialization,
    /// A device reduction downloaded its per-block values.
    #[cfg(feature = "cuda")]
    CudaReductionDownload,
    /// A device arithmetic output was allocated zeroed on the device.
    #[cfg(feature = "cuda")]
    CudaZeroOutput,
    /// A device arithmetic kernel ran on a non-empty region.
    #[cfg(feature = "cuda")]
    CudaArithmeticKernel,
    /// A device QR decomposition ran on one region.
    #[cfg(feature = "cuda")]
    CudaQrDecomposition,
    /// A whole-factor copy on a device assembly route.
    #[cfg(feature = "cuda")]
    CudaFactorCopy,
    /// A host-built assembly selector was uploaded.
    #[cfg(feature = "cuda")]
    CudaSelectorUpload,
    /// A device QR output was allocated zeroed on the device.
    #[cfg(feature = "cuda")]
    CudaQrZeroOutput,
    /// A device factor assembly GEMM ran.
    #[cfg(feature = "cuda")]
    CudaAssemblyGemm,
    /// A device SVD decomposition returned on one region.
    #[cfg(feature = "cuda")]
    CudaSvdDecomposition,
    /// Singular values those decompositions returned.
    #[cfg(feature = "cuda")]
    CudaSvdSpectrumScalar,
    /// A device SVD output was allocated zeroed on the device.
    #[cfg(feature = "cuda")]
    CudaSvdZeroOutput,
}

const EVENTS: usize = 32;
#[cfg(not(feature = "cuda"))]
const _: () = assert!((Event::DiagonalMaterialization as usize) < EVENTS);
#[cfg(feature = "cuda")]
const _: () = assert!((Event::CudaSvdZeroOutput as usize) < EVENTS);

/// Objects alive at once, whose peak a test bounds.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gauge {
    /// Device QR route scratch.
    #[cfg(feature = "cuda")]
    CudaQrScratch,
    /// Device SVD route scratch.
    #[cfg(feature = "cuda")]
    CudaSvdScratch,
}

const GAUGES: usize = 3;

/// A failure site a test can inject.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    /// The checked tensor product fails after its provider work, before
    /// scattering its payload.
    TensorProductScatter,
    /// Device `eigh_full` fails at one check of the named stage.
    #[cfg(feature = "cuda")]
    CudaEigh(&'static str),
    /// Device `svd_compact`'s per-block solve fails.
    #[cfg(feature = "cuda")]
    CudaSvd,
}

pub(super) struct Probe {
    counts: [usize; EVENTS],
    live: [usize; GAUGES],
    peak: [usize; GAUGES],
    fault: Option<(Fault, usize)>,
    dense: Option<Box<dyn symtn_dense::DenseExecutor + Send>>,
}

thread_local! {
    pub(super) static PROBE: RefCell<Probe> = const {
        RefCell::new(Probe {
            counts: [0; EVENTS],
            live: [0; GAUGES],
            peak: [0; GAUGES],
            fault: None,
            dense: None,
        })
    };
}

/// Records one `event`.
pub(crate) fn hit(event: Event) {
    add(event, 1);
}

/// Records `count` occurrences of `event`.
pub(crate) fn add(event: Event, count: usize) {
    PROBE.with(|probe| probe.borrow_mut().counts[event as usize] += count);
}

/// One more `gauge` object is alive.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn enter(gauge: Gauge) {
    PROBE.with(|probe| {
        let probe = &mut *probe.borrow_mut();
        let live = &mut probe.live[gauge as usize];
        *live += 1;
        probe.peak[gauge as usize] = probe.peak[gauge as usize].max(*live);
    });
}

/// One `gauge` object was released.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) fn leave(gauge: Gauge) {
    PROBE.with(|probe| probe.borrow_mut().live[gauge as usize] -= 1);
}

/// What this thread recorded since [`record`] returned this guard.
pub(crate) struct Recording {
    counts: [usize; EVENTS],
    #[cfg(feature = "cuda")]
    live: [usize; GAUGES],
}

/// Starts a recording. It restarts every gauge's peak at its current
/// value, so recordings must not nest.
pub(crate) fn record() -> Recording {
    PROBE.with(|probe| {
        let probe = &mut *probe.borrow_mut();
        probe.peak = probe.live;
        Recording {
            counts: probe.counts,
            #[cfg(feature = "cuda")]
            live: probe.live,
        }
    })
}

impl Recording {
    /// Occurrences of `event` since the recording started.
    pub(crate) fn get(&self, event: Event) -> usize {
        PROBE.with(|probe| probe.borrow().counts[event as usize]) - self.counts[event as usize]
    }

    /// `(live, peak)` of `gauge` above its value at the start.
    #[cfg(feature = "cuda")]
    pub(crate) fn gauge(&self, gauge: Gauge) -> (usize, usize) {
        let start = self.live[gauge as usize];
        PROBE.with(|probe| {
            let probe = probe.borrow();
            (
                probe.live[gauge as usize] - start,
                probe.peak[gauge as usize] - start,
            )
        })
    }
}

/// Arms `fault` to fire at its `ordinal`-th (one-based) [`fires`] check.
pub(crate) fn arm(fault: Fault, ordinal: usize) {
    PROBE.with(|probe| probe.borrow_mut().fault = Some((fault, ordinal)));
}

/// Disarms any armed fault.
#[cfg(feature = "cuda")]
pub(crate) fn disarm() {
    PROBE.with(|probe| probe.borrow_mut().fault = None);
}

/// Whether the armed `fault` fires at this check; a fired fault disarms.
pub(crate) fn fires(fault: Fault) -> bool {
    PROBE.with(|probe| {
        let armed = &mut probe.borrow_mut().fault;
        match *armed {
            Some((armed_fault, 1)) if armed_fault == fault => {
                *armed = None;
                true
            }
            Some((armed_fault, ordinal)) if armed_fault == fault => {
                *armed = Some((fault, ordinal - 1));
                false
            }
            _ => false,
        }
    })
}

/// While the returned guard lives, every factorization on this thread
/// runs on `executor` instead of a fresh default one (the facade's only
/// dense-executor seam is this test hook); dropping the guard restores
/// the previous injection.
pub(crate) fn inject_dense(executor: Box<dyn symtn_dense::DenseExecutor + Send>) -> DenseInjection {
    let previous = PROBE.with(|probe| probe.borrow_mut().dense.replace(executor));
    DenseInjection {
        previous: Some(previous),
    }
}

pub(crate) struct DenseInjection {
    previous: Option<Option<Box<dyn symtn_dense::DenseExecutor + Send>>>,
}

impl Drop for DenseInjection {
    fn drop(&mut self) {
        let previous = self.previous.take().flatten();
        PROBE.with(|probe| probe.borrow_mut().dense = previous);
    }
}

pub(crate) fn take_injected_dense() -> Option<Box<dyn symtn_dense::DenseExecutor + Send>> {
    PROBE.with(|probe| probe.borrow_mut().dense.take())
}

pub(crate) fn return_injected_dense(executor: Box<dyn symtn_dense::DenseExecutor + Send>) {
    PROBE.with(|probe| probe.borrow_mut().dense = Some(executor));
}
