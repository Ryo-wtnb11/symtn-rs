//! The device contraction scratch: the buffers an eager contraction and a
//! stacked one materialize transformed operands and a core destination into.
//! The stage sequence that uses them is `contract/route_cuda.rs`.

use std::any::{Any, TypeId};

use symtn_dense::{CudaDenseContext, CudaRegion, CudaScalar};
use symtn_operations::cuda::CudaStorage;

use crate::OperationError;

/// Device scratch a general contraction materializes its transformed operands
/// and its core result into: two source buffers and one core-destination
/// buffer per (payload dtype, device context), grown monotonically. A stacked
/// contraction holds its `B` members in the same buffers.
///
/// It is execution scratch, not a semantic cache. A source buffer is written
/// in overwrite mode before it is read (every active block assigned, every
/// inactive layout zeroed), so it never needs a reset; the core-destination
/// buffer has its active blocks written by the core GEMMs and the plan's
/// inactive destination blocks zeroed after them. An eager call zeroes them
/// every time; a stacked one skips blocks its predecessor left zero
/// ([`ScratchEntry::core_zeros`]).
/// Dropping it changes nothing but the cost of
/// the next contraction.
///
/// Each buffer is narrowed to exactly the length the replay admits
/// (`set_active_len`) rather than reallocated, so alternating operand sizes
/// pay one allocation — one device memset — per high-water mark only.
///
/// It also holds the host region list the replay zeroes a destination's
/// inactive core blocks through, rewritten in place from the core plan on
/// each call that zeroes.
#[derive(Default)]
pub struct CudaContractScratch {
    pub(in crate::contract) entries: Vec<ScratchEntry>,
    pub(in crate::contract) zero_regions: Vec<CudaRegion>,
}

pub(in crate::contract) struct ScratchEntry {
    scalar: TypeId,
    context: u64,
    bytes: usize,
    /// Blocks of the core-destination buffer that hold zeros, each with a
    /// trailing member axis: what the last stacked contraction left. Emptied
    /// before any other write to that buffer.
    core_zeros: Vec<CudaRegion>,
    /// `ScratchBuffers<D>` for the entry's `scalar`: a device buffer carries
    /// its payload dtype, so one entry per dtype.
    buffers: Box<dyn Any + Send>,
}

pub(in crate::contract) struct ScratchBuffers<D: CudaScalar> {
    pub(in crate::contract) lhs: Option<CudaStorage<D>>,
    pub(in crate::contract) rhs: Option<CudaStorage<D>>,
    pub(in crate::contract) dst: Option<CudaStorage<D>>,
}

impl CudaContractScratch {
    /// Device bytes the scratch buffers hold (their allocations, not their
    /// active prefixes).
    pub fn device_bytes(&self) -> usize {
        self.entries
            .iter()
            .fold(0usize, |total, entry| total.saturating_add(entry.bytes))
    }

    /// Host bytes the scratch keeps: the entry list, each entry's boxed
    /// buffer handles, and the zero-region lists with their regions' heap.
    pub fn host_bytes(&self) -> usize {
        let entries = self
            .entries
            .capacity()
            .saturating_mul(size_of::<ScratchEntry>())
            .saturating_add(
                self.entries
                    .len()
                    .saturating_mul(size_of::<ScratchBuffers<f64>>()),
            );
        self.entries
            .iter()
            .map(|entry| &entry.core_zeros)
            .chain([&self.zero_regions])
            .fold(entries, |total, regions| {
                regions.iter().fold(
                    total
                        .saturating_add(regions.capacity().saturating_mul(size_of::<CudaRegion>())),
                    |total, region| total.saturating_add(region.retained_heap_bytes()),
                )
            })
    }

    /// The first source buffer with `len` elements active, for work other than
    /// a contraction. Its contents are arbitrary; no contraction reads them.
    pub fn buffer<D: CudaScalar + 'static>(
        &mut self,
        ctx: &mut CudaDenseContext,
        len: usize,
    ) -> Result<&mut CudaStorage<D>, OperationError> {
        let slots = scratch_entry::<D>(&mut self.entries, ctx.identity())?;
        Ok(grow(ctx, &mut slots.buffers.lhs, slots.bytes, len)?.0)
    }

    /// Releases every scratch buffer. A memory decision, never a correctness
    /// one: the next contraction grows what it needs again.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.zero_regions = Vec::new();
    }
}

/// The scratch of one payload dtype and context, borrowed for a stage.
pub(in crate::contract) struct ScratchSlots<'a, D: CudaScalar> {
    pub(in crate::contract) bytes: &'a mut usize,
    /// [`ScratchEntry::core_zeros`].
    pub(in crate::contract) core_zeros: &'a mut Vec<CudaRegion>,
    pub(in crate::contract) buffers: &'a mut ScratchBuffers<D>,
}

pub(in crate::contract) fn scratch_entry<D: CudaScalar + 'static>(
    entries: &mut Vec<ScratchEntry>,
    context: u64,
) -> Result<ScratchSlots<'_, D>, OperationError> {
    {
        let scalar = TypeId::of::<D>();
        let index = match entries
            .iter()
            .position(|entry| entry.scalar == scalar && entry.context == context)
        {
            Some(index) => index,
            None => {
                entries.push(ScratchEntry {
                    scalar,
                    context,
                    bytes: 0,
                    core_zeros: Vec::new(),
                    buffers: Box::new(ScratchBuffers::<D> {
                        lhs: None,
                        rhs: None,
                        dst: None,
                    }),
                });
                entries.len() - 1
            }
        };
        let ScratchEntry {
            bytes,
            core_zeros,
            buffers,
            ..
        } = &mut entries[index];
        let buffers =
            buffers
                .downcast_mut::<ScratchBuffers<D>>()
                .ok_or(OperationError::InvalidArgument {
                    message: "device contraction scratch entry holds another payload dtype",
                })?;
        Ok(ScratchSlots {
            bytes,
            core_zeros,
            buffers,
        })
    }
}

#[cfg(test)]
impl CudaContractScratch {
    /// Overwrites every retained core-destination buffer of payload `D` with
    /// `value` over its whole allocation; returns the elements poisoned.
    pub(crate) fn poison_core_destination<D: CudaScalar + 'static>(
        &mut self,
        ctx: &CudaDenseContext,
        value: D,
    ) -> usize {
        let mut poisoned = 0;
        for entry in &mut self.entries {
            let Some(buffers) = entry.buffers.downcast_mut::<ScratchBuffers<D>>() else {
                continue;
            };
            if let Some(dst) = buffers.dst.as_mut() {
                entry.core_zeros.clear();
                let (capacity, active) = (dst.0.capacity(), dst.0.len());
                let mut fresh = CudaStorage::<D>::upload_owned(ctx, vec![value; capacity]).unwrap();
                fresh.0.set_active_len(active).unwrap();
                *dst = fresh;
                poisoned += capacity;
            }
        }
        poisoned
    }
}

/// Makes `slot` hold at least `len` elements and narrows it to exactly `len`;
/// `true` when the buffer is new, so every element is zero.
pub(in crate::contract) fn grow<'a, D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    slot: &'a mut Option<CudaStorage<D>>,
    bytes: &mut usize,
    len: usize,
) -> Result<(&'a mut CudaStorage<D>, bool), OperationError> {
    let capacity = slot.as_ref().map(|buffer| buffer.0.capacity());
    let fresh = capacity.is_none_or(|capacity| capacity < len);
    if fresh {
        // Why zeroed although every element a replay reads is written
        // first: Tenferro's uninitialized allocation yields an owned tensor
        // only through `unsafe` `UninitOutput::assume_init`, so growth pays
        // one device memset.
        let grown = CudaStorage::<D>::zeros(ctx, len)?;
        let size = core::mem::size_of::<D>();
        *bytes = bytes
            .saturating_sub(capacity.unwrap_or(0).saturating_mul(size))
            .saturating_add(len.saturating_mul(size));
        *slot = Some(grown);
    }
    let buffer = slot.as_mut().ok_or(OperationError::InvalidArgument {
        message: "device contraction scratch was not grown",
    })?;
    buffer
        .0
        .set_active_len(len)
        .map_err(OperationError::Dense)?;
    Ok((buffer, fresh))
}
