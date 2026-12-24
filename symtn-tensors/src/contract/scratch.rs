use num_traits::One;
use symtn_core::Placement;
use symtn_operations::stacked::StackedDirectReplay;

use crate::{host_scratch::HostScratchBuffer, ReportsPlacement};

use super::route_host::HostRouteScratch;

/// Host scratch workspace of the contraction routes, of one tensor or a
/// stack: the owned source copies, the one core destination, which a CopyC
/// temporary and a `DynamicTree` core destination share (one route per call),
/// and the last member expansion of a stacked core. The expansion belongs to
/// one core plan and member count; another stacked core replaces it.
///
/// The route artifact is the single structure authority of each buffer, so
/// the buffers carry no space tag. Device lowering uses a separate device
/// scratch workspace.
pub(crate) struct DynamicFusionScratchWorkspace<T, C = f64> {
    lhs: HostScratchBuffer<T>,
    rhs: HostScratchBuffer<T>,
    dst: HostScratchBuffer<T>,
    stacked: Option<StackedDirectReplay<C>>,
}

impl<T, C> Default for DynamicFusionScratchWorkspace<T, C> {
    fn default() -> Self {
        Self {
            lhs: HostScratchBuffer::default(),
            rhs: HostScratchBuffer::default(),
            dst: HostScratchBuffer::default(),
            stacked: None,
        }
    }
}

impl<T, C: Copy + PartialEq + One> DynamicFusionScratchWorkspace<T, C> {
    /// The scratch of one route replay. No buffer's content outlives a call:
    /// a core destination's inactive blocks are zero-filled on every one.
    pub(super) fn route_scratch(&mut self) -> HostRouteScratch<'_, T, C> {
        HostRouteScratch {
            lhs: &mut self.lhs,
            rhs: &mut self.rhs,
            core_dst: &mut self.dst,
            stacked: &mut self.stacked,
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        [&self.lhs, &self.rhs, &self.dst].into_iter().fold(
            self.stacked
                .as_ref()
                .map_or(0, StackedDirectReplay::retained_bytes),
            |bytes, buffer| {
                bytes.saturating_add(buffer.capacity().saturating_mul(std::mem::size_of::<T>()))
            },
        )
    }

    /// Offers the operand copies, the core destination
    /// ([`HostScratchBuffer::shed_if`]) and the member expansion, which grows
    /// with the member count as they do, to `shed`.
    pub(crate) fn shed_payload_buffers(&mut self, shed: &mut dyn FnMut(usize) -> bool) {
        for buffer in [&mut self.lhs, &mut self.rhs, &mut self.dst] {
            buffer.shed_if(shed);
        }
        if let Some(replay) = &self.stacked {
            let bytes = replay.retained_bytes();
            if bytes > 0 && shed(bytes) {
                self.stacked = None;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn dst_data_mut(&mut self) -> Option<&mut [T]> {
        (!self.dst.is_empty()).then(|| self.dst.as_mut_slice())
    }
}

impl<T, C> ReportsPlacement for DynamicFusionScratchWorkspace<T, C> {
    #[inline]
    fn placement(&self) -> Placement {
        Placement::Host
    }
}

#[cfg(test)]
mod tests;
