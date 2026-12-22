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
/// A single engine fills one slot that serves every storage; a
/// `HeteroEngine` fills a CPU slot and one slot per CUDA ordinal.
pub struct Engines<'a> {
    slots: Slots<'a>,
}

impl core::fmt::Debug for Engines<'_> {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.debug_struct("Engines").finish_non_exhaustive()
    }
}

enum Slots<'a> {
    Single(&'a mut dyn Engine),
    #[cfg(feature = "cuda")]
    Hetero {
        cpu: &'a mut dyn Engine,
        cuda: &'a mut [symtn_dense::CudaEngine],
        ordinals: &'a [usize],
    },
    /// An [`super::AdSession`]'s engine and state: Host payloads run on the
    /// engine, and a tracked operation records on it.
    #[cfg(feature = "autodiff")]
    Ad(
        &'a mut dyn tenferro_runtime::ExecutionEngine,
        &'a super::autodiff::SessionState,
    ),
}

impl<'a> Engines<'a> {
    pub(crate) fn single(engine: &'a mut dyn Engine) -> Self {
        Self {
            slots: Slots::Single(engine),
        }
    }

    /// `cuda[i]` runs ordinal `ordinals[i]`.
    #[cfg(feature = "cuda")]
    pub(crate) fn hetero(
        cpu: &'a mut dyn Engine,
        cuda: &'a mut [symtn_dense::CudaEngine],
        ordinals: &'a [usize],
    ) -> Self {
        Self {
            slots: Slots::Hetero {
                cpu,
                cuda,
                ordinals,
            },
        }
    }

    #[cfg(feature = "autodiff")]
    pub(crate) fn ad(
        engine: &'a mut dyn tenferro_runtime::ExecutionEngine,
        state: &'a super::autodiff::SessionState,
    ) -> Self {
        Self {
            slots: Slots::Ad(engine, state),
        }
    }

    /// The engine a tracked operation records on: `None` outside an
    /// [`super::AdSession`].
    #[cfg(feature = "autodiff")]
    pub(crate) fn ad_engine(&mut self) -> Option<&mut dyn tenferro_runtime::ExecutionEngine> {
        match &mut self.slots {
            Slots::Ad(engine, _) => Some(&mut **engine),
            _ => None,
        }
    }

    /// The state of the [`super::AdSession`] the set came from.
    #[cfg(feature = "autodiff")]
    pub(crate) fn ad_state(&self) -> Option<&'a super::autodiff::SessionState> {
        match &self.slots {
            Slots::Ad(_, state) => Some(state),
            _ => None,
        }
    }

    /// The slot that runs Host payloads. Callers reach it only through
    /// `Sealed::resolve`.
    pub(crate) fn host(&mut self) -> &mut dyn Engine {
        match &mut self.slots {
            Slots::Single(engine) => &mut **engine,
            #[cfg(feature = "cuda")]
            Slots::Hetero { cpu, .. } => &mut **cpu,
            #[cfg(feature = "autodiff")]
            Slots::Ad(engine, _) => &mut **engine,
        }
    }

    /// The slot that runs CUDA payloads on `ordinal` (any CUDA slot for
    /// `None`).
    ///
    /// Why a missing slot still yields an engine rather than an error: the
    /// refusal belongs to the admission point that receives it, so an
    /// operation reports its structural errors first, exactly as when the
    /// caller passes the wrong single engine. Another ordinal's CUDA engine
    /// is refused by the ownership check (`PlacementMismatch`), and the CPU
    /// slot, when no CUDA slot exists, by `cuda_call`.
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda(&mut self, ordinal: Option<usize>) -> &mut dyn Engine {
        match &mut self.slots {
            Slots::Single(engine) => &mut **engine,
            #[cfg(feature = "autodiff")]
            Slots::Ad(engine, _) => &mut **engine,
            Slots::Hetero {
                cpu,
                cuda,
                ordinals,
            } => match cuda.get_mut(cuda_slot(ordinals, ordinal)) {
                Some(engine) => engine,
                None => &mut **cpu,
            },
        }
    }
}

#[cfg(feature = "cuda")]
impl Engines<'_> {
    /// The set's engines for one orchestrated stage: every part in turn on
    /// one shared engine, or the Host part on the CPU slot and each device
    /// part on its own ordinal's engine.
    pub(crate) fn stage(
        &mut self,
    ) -> super::hetero::StageEngines<'_, symtn_core::Device, symtn_dense::CudaEngine> {
        match &mut self.slots {
            Slots::Single(engine) => super::hetero::StageEngines::Shared(&mut **engine),
            #[cfg(feature = "autodiff")]
            Slots::Ad(engine, _) => super::hetero::StageEngines::Shared(&mut **engine),
            Slots::Hetero {
                cpu,
                cuda,
                ordinals,
            } => super::hetero::StageEngines::Split {
                local: (symtn_core::Device::Host, &mut **cpu),
                others: ordinals
                    .iter()
                    .zip(cuda.iter_mut())
                    .map(|(&ordinal, engine)| (symtn_core::Device::Cuda(ordinal), engine))
                    .collect(),
            },
        }
    }
}

/// The CUDA slot for `ordinal`: its own when the set holds one, else the
/// first (whose engine the ownership check then refuses).
#[cfg(feature = "cuda")]
fn cuda_slot(ordinals: &[usize], ordinal: Option<usize>) -> usize {
    ordinal
        .and_then(|ordinal| ordinals.iter().position(|&o| o == ordinal))
        .unwrap_or(0)
}

/// Reborrows every slot, so an operation that re-enters a public operation
/// with its set keeps the CUDA slots.
impl ExecContext for Engines<'_> {
    fn engines(&mut self) -> Engines<'_> {
        let slots = match &mut self.slots {
            Slots::Single(engine) => Slots::Single(&mut **engine),
            #[cfg(feature = "cuda")]
            Slots::Hetero {
                cpu,
                cuda,
                ordinals,
            } => Slots::Hetero {
                cpu: &mut **cpu,
                cuda,
                ordinals,
            },
            #[cfg(feature = "autodiff")]
            Slots::Ad(engine, state) => Slots::Ad(&mut **engine, state),
        };
        Engines { slots }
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

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn a_reborrowed_hetero_set_keeps_every_slot() {
        let mut cpu = symtn_dense::CpuEngine::serial();
        let ordinals = [3, 5];
        let mut engines = Engines::hetero(&mut cpu, &mut [], &ordinals);
        let reborrowed = ExecContext::engines(&mut engines);
        assert!(matches!(
            reborrowed.slots,
            Slots::Hetero {
                ordinals: &[3, 5],
                ..
            }
        ));
    }

    #[test]
    fn a_cuda_payload_resolves_to_the_slot_of_its_ordinal() {
        let ordinals = [3, 5];
        assert_eq!(cuda_slot(&ordinals, Some(5)), 1);
        assert_eq!(cuda_slot(&ordinals, Some(3)), 0);
        // No slot for the ordinal: the first, which the ownership check refuses.
        assert_eq!(cuda_slot(&ordinals, Some(4)), 0);
        assert_eq!(cuda_slot(&ordinals, None), 0);
    }
}
