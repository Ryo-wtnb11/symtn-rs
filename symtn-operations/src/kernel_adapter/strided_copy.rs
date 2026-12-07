use core::num::NonZeroUsize;
use core::time::Duration;

use strided_kernel::execution::{parallel_width, KernelClass};

use crate::host_pool::Exec;

/// Strided's flat `Copy` model of `elements` elements: the one place symtn
/// prices a strided copy, whether it asks for a width on a token, before a
/// token exists (an engine's view), or only whether the copy pays at a known
/// dispatch cost (the leaf gate's admission).
///
/// The model is strided's: its serial time is `KernelClass::Copy`'s estimate
/// and its width on a token is `parallel_width`. The gate's O(1) rejection,
/// binary search and memo stay in `LeafGate` and `GateKeys`: they
/// accelerate the question `width > 1`, they do not change its answer.
#[derive(Clone, Copy)]
pub(crate) struct StridedCopy {
    elements: usize,
}

impl StridedCopy {
    pub(crate) fn new(elements: usize) -> Self {
        Self { elements }
    }

    /// Strided's serial time of the copy.
    #[inline]
    pub(crate) fn serial(self) -> Duration {
        KernelClass::Copy.estimate(self.elements)
    }

    /// Strided's width on `token`: `parallel_width(token, Copy, elements)`.
    #[inline]
    pub(crate) fn width(self, token: &Exec<'_>) -> NonZeroUsize {
        parallel_width(token, KernelClass::Copy, self.elements)
    }

    /// Whether the copy pays one section of `width` participants on `token`.
    #[inline]
    pub(crate) fn pays_on(self, token: &Exec<'_>, width: NonZeroUsize) -> bool {
        token.pays(self.serial(), 1, width)
    }

    /// Whether the copy pays one section whose dispatch costs `cost`.
    #[cfg(feature = "tenferro")]
    #[inline]
    pub(crate) fn pays_at_cost(self, cost: Duration) -> bool {
        tenferro_cpu::threadteam::pays_at(self.serial(), 1, cost)
    }
}

#[cfg(feature = "tenferro")]
impl symtn_dense::cost::CostModel for StridedCopy {
    type Time = Duration;

    /// Strided's width when offered `budget` slots: on a token, its own
    /// `parallel_width`, which reads the token's budget, so `budget` must be
    /// the place's; on an engine view, the same rule over the engine's team
    /// row, after an O(1) rejection against the row's cheapest section. Not
    /// capped at the element count: a flat chunker caps it itself.
    fn grant(
        &self,
        place: symtn_dense::cost::Place<'_>,
        budget: usize,
    ) -> symtn_dense::cost::Grant {
        use symtn_dense::cost::{single, Place};
        use tenferro_cpu::threadteam::{pays_at, width_for_by, DispatchKind};
        let width = match place {
            Place::Exec(exec) => {
                debug_assert_eq!(budget, place.budget());
                self.width(exec.token_ref()).get()
            }
            Place::Token(token) => {
                debug_assert_eq!(budget, place.budget());
                self.width(token).get()
            }
            Place::Engine { team, row, .. } => match NonZeroUsize::new(budget) {
                Some(budget) if team && budget.get() >= 2 => {
                    let serial = self.serial();
                    if pays_at(serial, 1, row.min_cost(DispatchKind::Team)) {
                        width_for_by(serial, 1, budget, |k| place.dispatch(k)).get()
                    } else {
                        1
                    }
                }
                _ => 1,
            },
        };
        single(width)
    }

    fn time(
        &self,
        place: symtn_dense::cost::Place<'_>,
        grant: symtn_dense::cost::Grant,
    ) -> Duration {
        symtn_dense::cost::item_time(place, self.serial(), grant[0])
    }
}
