use super::*;
use crate::Engines;
use symtn_dense::Engine;
use symtn_matrixalgebra::FactorScalar;

/// The execution scratch of one operation (tree-transform and contraction
/// lanes), checked out of the caller's CPU or CUDA engine for a transform or
/// contraction, of one tensor or a stack, and checked back in
/// ([`crate::scratch`]).
/// It holds only the lanes the operation used (the first inline, any later
/// one boxed; see [`Ctxs`]), structural state and scratch; the operation runs
/// on the caller's engine.
pub(crate) struct ContextLease(TensorExecutionContext);

/// A transform or contraction lease, as the caller's CPU or CUDA engine keeps it.
///
/// Why boxed: the context is about 9.7 KB inline, and checkout and check-in
/// move the lease by value through the engine's store; inline, those moves
/// cost more per small operation than the warm lease saves. A warm engine
/// allocates the box once, not per call.
type EngineLease = Box<ContextLease>;

// The engine's extension store keeps only `Send` values, and an engine lease
// must stay one pointer.
const _: () = assert!(std::mem::size_of::<Option<EngineLease>>() == std::mem::size_of::<usize>());
const _: fn() = || {
    fn send<T: Send>() {}
    send::<EngineLease>();
};

impl ContextLease {
    pub(crate) fn new() -> Self {
        Self(TensorExecutionContext::new())
    }

    /// The lease the caller's CPU or CUDA engine keeps from an earlier eager
    /// transform or contraction, else a fresh one (one allocation, its box).
    /// The engine keeps an empty slot meanwhile, so a nested call builds its
    /// own.
    fn checkout(engine: &mut dyn Engine) -> EngineLease {
        symtn_dense::engine_slot::checkout::<EngineLease>(engine)
            .unwrap_or_else(|| Box::new(Self::new()))
    }

    /// Returns this lease to the caller's CPU or CUDA engine, which keeps it when its
    /// whole ledger, its box included, fits the engine's extension-store
    /// limits next to every other entry; all of it is need, so an automatic
    /// limit rises to hold it. Otherwise the lease first sheds
    /// payload buffers ([`Self::engine_shed`]) and is kept if it then fits,
    /// and dropped if not.
    fn checkin(self: EngineLease, engine: &mut dyn Engine) {
        symtn_dense::engine_slot::checkin(
            engine,
            self,
            Self::engine_charge,
            Self::engine_charge,
            Self::engine_shed,
        );
    }

    /// Runs `f` on the lease the caller's CPU or CUDA engine keeps (a fresh one when it
    /// keeps none) and checks the lease back in when `f` returns, whatever it
    /// returns: an operation that failed leaves only scratch behind, never
    /// results. A panic in `f` drops the lease, and the next call builds a
    /// fresh one. Every eager transform and contraction takes its context
    /// through this scope; nothing else can take or return the lease.
    /// `slot` picks the engine of the set that keeps the lease: the one that
    /// runs the operation's storage.
    pub(crate) fn with_engine<T>(
        engines: &mut Engines<'_>,
        slot: for<'e, 'x> fn(&'e mut Engines<'x>) -> &'e mut dyn Engine,
        f: impl FnOnce(&mut Engines<'_>, &mut Self) -> T,
    ) -> T {
        let mut lease = Self::checkout(slot(engines));
        let result = f(engines, &mut lease);
        lease.checkin(slot(engines));
        result
    }

    #[allow(
        clippy::borrowed_box,
        reason = "the engine slot charges the value it keeps, which is the box"
    )]
    fn engine_charge(lease: &EngineLease) -> usize {
        std::mem::size_of::<Self>().saturating_add(lease.retained_bytes())
    }

    /// Releases payload-sized buffers, largest first, until the engine
    /// charge is at most `budget` or none is left; the structure-derived state
    /// stays, so the next call rebuilds only what was released. Why largest
    /// first: it frees the excess with the fewest buffers to rebuild, and
    /// needs no per-buffer use clock. Ceiling: it can release the buffer the
    /// next call needs; a use stamp would pick better if that shows up.
    fn engine_shed(lease: &mut EngineLease, budget: usize) {
        let target = budget.saturating_sub(std::mem::size_of::<Self>());
        // ponytail: one pass per released buffer, O(released x buffers) over
        // a few dozen buffers, and no allocation on the shedding path.
        while lease.retained_bytes() > target {
            let mut largest = 0;
            lease.0.shed_payload_buffers(&mut |bytes| {
                largest = largest.max(bytes);
                false
            });
            if largest == 0 {
                return;
            }
            let mut released = false;
            lease.0.shed_payload_buffers(&mut |bytes| {
                let release = !released && bytes == largest;
                released |= release;
                release
            });
        }
    }

    /// Every buffer this lease retains: each built lane's ledger and the
    /// boxes of boxed lanes.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.0.retained_bytes()
    }

    /// The context for one call.
    pub(crate) fn context(&mut self) -> &mut TensorExecutionContext {
        &mut self.0
    }
}

/// The solver's output buffers of a stacked factorization with factors of
/// `F` and spectra of `V`, kept by the caller's CPU engine between calls ([`crate::scratch`]).
/// A slot of its own beside [`ContextLease`]: the factorization uses no
/// transform or contraction lane.
pub(crate) struct StackFactorScratch<F, V> {
    payload: Vec<F>,
    spectra: Vec<V>,
}

impl<F: FactorScalar, V: FactorScalar> StackFactorScratch<F, V> {
    /// Runs `f` on the engine with buffers of `payload` and `spectra`
    /// elements of unspecified content, and returns them to the engine
    /// whatever `f` returns. A panic drops them.
    pub(crate) fn with_engine<T>(
        engine: &mut dyn Engine,
        (payload, spectra): (usize, usize),
        f: impl FnOnce(&mut dyn Engine, &mut [F], &mut [V]) -> T,
    ) -> T {
        let mut scratch =
            symtn_dense::engine_slot::checkout::<Self>(engine).unwrap_or_else(|| Self {
                payload: Vec::new(),
                spectra: Vec::new(),
            });
        let result = f(
            engine,
            Self::prefix(&mut scratch.payload, payload),
            Self::prefix(&mut scratch.spectra, spectra),
        );
        symtn_dense::engine_slot::checkin(engine, scratch, Self::charge, Self::charge, Self::shed);
        result
    }

    /// The first `len` elements of `buffer`, replaced when too short by
    /// fresh zero pages, which the solving lanes then touch first. The old
    /// buffer is freed before the new one is allocated.
    fn prefix<E: FactorScalar>(buffer: &mut Vec<E>, len: usize) -> &mut [E] {
        if buffer.len() < len {
            *buffer = Vec::new();
            *buffer = symtn_tensors::zeroed_payload(len);
        }
        &mut buffer[..len]
    }

    fn charge(scratch: &Self) -> usize {
        std::mem::size_of_val(scratch.payload.as_slice())
            .saturating_add(std::mem::size_of_val(scratch.spectra.as_slice()))
    }

    /// Releases the factors, never the smaller buffer, then the spectra if
    /// they still exceed `budget`.
    fn shed(scratch: &mut Self, budget: usize) {
        scratch.payload = Vec::new();
        if Self::charge(scratch) > budget {
            scratch.spectra = Vec::new();
        }
    }
}

/// The dense executor one factorization owns for its duration. In unit
/// tests it may be one the probe injected, which returns to the probe on drop.
pub(crate) struct DenseLease {
    pub(crate) executor: Option<Box<dyn symtn_dense::DenseExecutor + Send>>,
    #[cfg(test)]
    injected: bool,
}

/// The dense executor of one factorization: descriptors and job scratch owned
/// by this invocation, dropped when it returns. It owns no threads; the
/// operation runs it on the caller's engine.
pub(crate) fn lease_dense() -> DenseLease {
    #[cfg(test)]
    {
        crate::typed::probe::hit(crate::typed::probe::Event::DenseLease);
        if let Some(executor) = crate::typed::probe::take_injected_dense() {
            return DenseLease {
                executor: Some(executor),
                injected: true,
            };
        }
    }
    DenseLease {
        executor: Some(Box::new(symtn_dense::DefaultDenseExecutor::new())),
        #[cfg(test)]
        injected: false,
    }
}

impl DenseLease {
    pub(crate) fn dense(&mut self) -> &mut (dyn symtn_dense::DenseExecutor + Send) {
        &mut **self
            .executor
            .as_mut()
            .expect("dense lease always owns an executor")
    }
}

#[cfg(test)]
impl Drop for DenseLease {
    fn drop(&mut self) {
        if self.injected && !std::thread::panicking() {
            if let Some(executor) = self.executor.take() {
                crate::typed::probe::return_injected_dense(executor);
            }
        }
    }
}
