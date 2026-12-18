use symtn_core::Placement;

use crate::{host_scratch::HostScratchBuffer, ReportsPlacement};

use super::route_host::HostRouteScratch;

/// Host scratch workspace of the eager contraction routes: the owned source
/// copies and the one core destination, which a CopyC temporary and a
/// `DynamicTree` core destination share (one route per call).
///
/// The route artifact is the single structure authority of each buffer, so
/// the buffers carry no space tag. Device lowering uses a separate device
/// scratch workspace.
#[derive(Clone, Debug)]
pub(crate) struct DynamicFusionScratchWorkspace<T> {
    lhs: HostScratchBuffer<T>,
    rhs: HostScratchBuffer<T>,
    dst: HostScratchBuffer<T>,
}

impl<T> Default for DynamicFusionScratchWorkspace<T> {
    fn default() -> Self {
        Self {
            lhs: HostScratchBuffer::default(),
            rhs: HostScratchBuffer::default(),
            dst: HostScratchBuffer::default(),
        }
    }
}

impl<T> DynamicFusionScratchWorkspace<T> {
    /// The eager route scratch: no core slot, so a core destination's
    /// inactive blocks are zero-filled on every call.
    pub(super) fn route_scratch<C>(&mut self) -> HostRouteScratch<'_, T, C> {
        HostRouteScratch {
            lhs: &mut self.lhs,
            rhs: &mut self.rhs,
            core_dst: &mut self.dst,
            core: None,
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        [&self.lhs, &self.rhs, &self.dst]
            .into_iter()
            .fold(0usize, |bytes, buffer| {
                bytes.saturating_add(buffer.capacity().saturating_mul(std::mem::size_of::<T>()))
            })
    }

    /// Offers the operand copies and the core destination to `shed`
    /// ([`HostScratchBuffer::shed_if`]).
    pub(crate) fn shed_payload_buffers(&mut self, shed: &mut dyn FnMut(usize) -> bool) {
        for buffer in [&mut self.lhs, &mut self.rhs, &mut self.dst] {
            buffer.shed_if(shed);
        }
    }

    #[cfg(test)]
    pub(crate) fn dst_data_mut(&mut self) -> Option<&mut [T]> {
        (!self.dst.is_empty()).then(|| self.dst.as_mut_slice())
    }
}

impl<T> ReportsPlacement for DynamicFusionScratchWorkspace<T> {
    #[inline]
    fn placement(&self) -> Placement {
        Placement::Host
    }
}

#[cfg(test)]
mod tests;
