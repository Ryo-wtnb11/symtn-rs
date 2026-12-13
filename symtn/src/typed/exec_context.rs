use super::Engine;

/// The engines a numerical call borrows.
///
/// Every engine is an execution context, so `&mut CpuEngine` and
/// `&mut dyn Engine` arguments both work. The context is borrowed for one
/// call: symtn does not retain the engine. An eager Host contraction leaves
/// its execution scratch in a CPU engine's extension store for the next call
/// on that engine ([`crate::scratch`]).
///
/// [`Engines`] has no public constructor: a type that wraps an engine
/// implements [`Self::engines`] by returning that engine's `engines()`.
pub trait ExecContext {
    /// The engine set the call runs on.
    fn engines(&mut self) -> Engines<'_>;
}

/// The engine set one call borrows from its [`ExecContext`].
///
/// An operation carries the whole set through its typed body and picks the
/// engine for a payload only where it admits that payload's storage, so the
/// order in which an operation reports its errors does not depend on the set.
/// A single engine fills the set's one slot.
pub struct Engines<'a> {
    engine: &'a mut dyn Engine,
}

impl<'a> Engines<'a> {
    pub(crate) fn single(engine: &'a mut dyn Engine) -> Self {
        Self { engine }
    }

    /// The slot that runs every storage while the set holds one engine.
    /// Callers reach it only through `Sealed::resolve`.
    pub(crate) fn slot(&mut self) -> &mut dyn Engine {
        &mut *self.engine
    }
}

impl ExecContext for Engines<'_> {
    fn engines(&mut self) -> Engines<'_> {
        Engines::single(&mut *self.engine)
    }
}

impl<E: Engine> ExecContext for E {
    fn engines(&mut self) -> Engines<'_> {
        Engines::single(self)
    }
}

// Why one impl per auto-trait combination: an erased engine that keeps a
// `Send` or `Sync` bound is a distinct object type, which a call taking
// `&mut dyn Engine` accepted by unsizing; the generic carrier argument needs
// each object type to be a context itself.
macro_rules! erased_engine_context {
    ($($object:ty),+ $(,)?) => {$(
        impl ExecContext for $object {
            fn engines(&mut self) -> Engines<'_> {
                Engines::single(self)
            }
        }
    )+};
}

erased_engine_context!(
    dyn Engine + '_,
    dyn Engine + Send + '_,
    dyn Engine + Sync + '_,
    dyn Engine + Send + Sync + '_,
);
