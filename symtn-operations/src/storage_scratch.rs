use crate::host_scratch::HostScratchBuffer;

/// Source/destination scratch of tree-transform replay: the packed source
/// columns and the packed destination columns between them.
#[derive(Clone, Debug)]
pub(crate) struct TreeTransformScratchBuffers<T> {
    source: HostScratchBuffer<T>,
    destination: HostScratchBuffer<T>,
}

impl<T> Default for TreeTransformScratchBuffers<T> {
    fn default() -> Self {
        Self {
            source: HostScratchBuffer::default(),
            destination: HostScratchBuffer::default(),
        }
    }
}

impl<T> TreeTransformScratchBuffers<T> {
    #[inline]
    pub fn source(&self) -> &HostScratchBuffer<T> {
        &self.source
    }

    #[inline]
    pub(crate) fn source_mut(&mut self) -> &mut HostScratchBuffer<T> {
        &mut self.source
    }

    #[inline]
    pub fn destination(&self) -> &HostScratchBuffer<T> {
        &self.destination
    }

    #[inline]
    pub(crate) fn destination_mut(&mut self) -> &mut HostScratchBuffer<T> {
        &mut self.destination
    }

    #[inline]
    pub(crate) fn source_and_destination_mut(
        &mut self,
    ) -> (&HostScratchBuffer<T>, &mut HostScratchBuffer<T>) {
        (&self.source, &mut self.destination)
    }

    /// Both buffers mutably, for a phase that writes both.
    #[inline]
    pub(crate) fn split_mut(&mut self) -> (&mut HostScratchBuffer<T>, &mut HostScratchBuffer<T>) {
        (&mut self.source, &mut self.destination)
    }
}
