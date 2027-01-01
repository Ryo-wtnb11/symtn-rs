//! Large blocks of dropped Host results, kept by the CPU engine for its next
//! results: [`take_block`] allocates a result, and the [`BlockHome`] the
//! result carries returns its block when it is dropped.
//!
//! The engine's store holds the only lasting strong reference to the shelf; a
//! result holds a weak one, so the blocks are freed with the engine, or with
//! [`clear`](super::clear), and a result may outlive both.

use std::any::Any;
use std::mem::size_of;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use tenferro_tensor::Engine;

use super::store;

/// Blocks of at most this many bytes are left to the process allocator. 32 MiB
/// is the largest size from which glibc reuses freed memory by itself: its
/// dynamic mmap threshold stops there, and larger blocks are mapped anew, each
/// page faulting again at its first write.
const REUSE_ABOVE: usize = 32 << 20;

/// The most bytes an engine keeps, over all payload types.
const KEPT_MOST: usize = 1 << 30;

struct Block {
    bytes: usize,
    /// An empty `Vec<D>` of `bytes` capacity.
    vec: Box<dyn Any + Send>,
}

/// The kept blocks, the one returned first in front.
struct Kept {
    blocks: Vec<Block>,
    bytes: usize,
    cap: usize,
}

impl Kept {
    /// Takes out the oldest blocks above the cap; the caller drops them after
    /// unlocking.
    #[must_use]
    fn excess(&mut self) -> Vec<Block> {
        let mut count = 0;
        while self.bytes > self.cap {
            self.bytes -= self.blocks[count].bytes;
            count += 1;
        }
        self.blocks.drain(..count).collect()
    }
}

pub(super) struct Shelf {
    kept: Mutex<Kept>,
    most: usize,
}

impl Shelf {
    fn new(most: usize) -> Self {
        Self {
            kept: Mutex::new(Kept {
                blocks: Vec::new(),
                bytes: 0,
                cap: most,
            }),
            most,
        }
    }

    /// Why a poisoned lock is entered: every update below leaves the list and
    /// its byte count consistent before anything can panic, and a payload's
    /// drop must not.
    fn lock(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn bytes(&self) -> usize {
        self.lock().bytes
    }

    /// Lets the shelf keep `room` bytes, at most its own maximum.
    pub(super) fn set_room(&self, room: usize) {
        let excess = {
            let mut kept = self.lock();
            kept.cap = room.min(self.most);
            kept.excess()
        };
        drop(excess);
    }

    /// The smallest kept block of `D` that holds `len` elements and is at most
    /// an eighth larger.
    fn take<D: Send + 'static>(&self, len: usize) -> Option<Vec<D>> {
        let fits = len..=len.saturating_add(len / 8);
        let mut kept = self.lock();
        let capacity = |block: &Block| block.vec.downcast_ref::<Vec<D>>().map(Vec::capacity);
        let (at, _) = kept
            .blocks
            .iter()
            .enumerate()
            .filter_map(|(at, block)| Some((at, capacity(block)?)))
            .filter(|(_, capacity)| fits.contains(capacity))
            .min_by_key(|&(_, capacity)| capacity)?;
        let block = kept.blocks.remove(at);
        kept.bytes -= block.bytes;
        drop(kept);
        block.vec.downcast().ok().map(|vec| *vec)
    }

    fn give<D: Copy + Send + 'static>(&self, mut vec: Vec<D>) {
        vec.clear();
        let bytes = vec.capacity().saturating_mul(size_of::<D>());
        let block = Block {
            bytes,
            vec: Box::new(vec),
        };
        let mut kept = self.lock();
        if bytes > kept.cap {
            drop(kept);
            return;
        }
        kept.blocks.push(block);
        kept.bytes += bytes;
        let excess = kept.excess();
        drop(kept);
        drop(excess);
    }
}

/// Where a result's block goes when the result is dropped.
#[derive(Debug)]
pub struct BlockHome(Weak<Shelf>);

impl core::fmt::Debug for Shelf {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.debug_struct("Shelf").finish_non_exhaustive()
    }
}

impl BlockHome {
    /// Returns `vec`'s block to the engine, on any thread; frees it when the
    /// engine or its kept blocks are gone, or when it does not fit.
    pub fn give<D: Copy + Send + 'static>(&self, vec: Vec<D>) {
        if let Some(shelf) = self.0.upgrade() {
            shelf.give(vec);
        }
    }
}

/// An empty `Vec` with room for `len` elements: a block `engine` kept, whose
/// old contents no safe code can read, or a new allocation of exactly `len`.
/// Results of at most 32 MiB never touch the engine.
pub fn take_block<D: Copy + Send + 'static>(engine: &mut dyn Engine, len: usize) -> Vec<D> {
    take_block_above(engine, len, REUSE_ABOVE, KEPT_MOST)
}

pub(super) fn take_block_above<D: Copy + Send + 'static>(
    engine: &mut dyn Engine,
    len: usize,
    above: usize,
    most: usize,
) -> Vec<D> {
    if len.saturating_mul(size_of::<D>()) > above {
        let shelf = store::with_store(engine, |s, host| {
            store::shelf_or_insert(s, host, || Shelf::new(most))
        });
        if let Some(vec) = shelf.flatten().and_then(|shelf| shelf.take(len)) {
            return vec;
        }
    }
    Vec::with_capacity(len)
}

/// The home of a result whose block holds `capacity` elements of `D`; `None`
/// at 32 MiB and below, and on an engine that keeps no blocks yet, because it
/// has not asked [`take_block`] for a larger one: that block is freed, even if
/// a later request could have used it.
///
/// Brings the room of the kept blocks up to date. Why not [`take_block`]: it
/// runs while the operation has its scratch checked out, which the store then
/// does not count.
pub fn block_home<D>(engine: &mut dyn Engine, capacity: usize) -> Option<BlockHome> {
    block_home_above::<D>(engine, capacity, REUSE_ABOVE)
}

pub(super) fn block_home_above<D>(
    engine: &mut dyn Engine,
    capacity: usize,
    above: usize,
) -> Option<BlockHome> {
    if capacity.saturating_mul(size_of::<D>()) <= above {
        return None;
    }
    let shelf = store::with_store(engine, |s, _| store::fitted_shelf(s)).flatten()?;
    Some(BlockHome(Arc::downgrade(&shelf)))
}

#[cfg(test)]
mod tests;
