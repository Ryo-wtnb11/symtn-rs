//! The one placement entry: [`TensorMap::place`] and
//! [`StackedTensorMap::place`] move a payload to the storage the given
//! engine computes with.

use super::storage::sealed;
use super::*;

/// Where a payload stored as `Self` lands when it is placed for engine `E`
/// ([`Self::Dest`]), and the move there: an upload, a download, or nothing
/// when the payload is already there.
///
/// The pairs are listed at [`TensorMap::place`].
///
/// Why one impl per (stored storage, engine) pair rather than a destination
/// storage associated with the engine alone: the move depends on both ends,
/// and an engine that places each block separately later maps to its own
/// destination storage with one more impl, without changing this entry. The
/// engine type, not a runtime value, picks the destination, so the result
/// type is known at the call: an erased `&mut dyn Engine` cannot be placed
/// for.
pub trait PlaceExec<D, E>: TensorStorage<D> + sealed::Sealed + Sized {
    /// The storage the payload lands in.
    type Dest: TensorStorage<D>;

    /// [`TensorMap::place`] for this storage and engine.
    fn place_tensor<R>(
        engine: &mut E,
        _: ExecToken,
        tensor: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Self::Dest>, Error>;

    /// [`StackedTensorMap::place`] for this storage and engine.
    fn place_stack<R>(
        engine: &mut E,
        _: ExecToken,
        stack: &StackedTensorMap<R, D, Self>,
    ) -> Result<StackedTensorMap<R, D, Self::Dest>, Error>;
}

impl<R, D, S> TensorMap<R, D, S> {
    /// This tensor on the storage `engine` computes with: a Host tensor for
    /// a [`CpuEngine`], a device tensor of that engine for a `CudaEngine`,
    /// block by block for a `HeteroEngine`:
    ///
    /// | stored as         | engine       | lands as          | move                                  |
    /// |-------------------|--------------|-------------------|---------------------------------------|
    /// | `Vec<D>`          | `CpuEngine`  | `Vec<D>`          | none (a stack: one Host copy)         |
    /// | `Vec<D>`          | `CudaEngine` | `CudaStorage<D>`  | one upload into that engine           |
    /// | `CudaStorage<D>`  | `CudaEngine` | `CudaStorage<D>`  | none (a stack: one device copy); the engine must own it |
    /// | `CudaStorage<D>`  | `CpuEngine`  | `Vec<D>`          | one download by the owning runtime    |
    ///
    /// `HeteroEngine::by` (feature `cuda`) places any of these into `Mixed<D>`
    /// storage, each block where the caller's function says; a `CpuEngine` or
    /// a `CudaEngine` gathers a `Mixed<D>` payload into its own storage.
    ///
    /// A tensor already there is returned without a transfer, sharing this
    /// tensor's payload. A Host tensor placed for a `CudaEngine` is uploaded
    /// into that engine: dense storage directly, compact diagonal storage
    /// expanded to dense on the device (a roundtrip stays dense), and a lazy
    /// adjoint transfers only its canonical parent and stays a lazy view. A
    /// device tensor placed for a `CudaEngine` must belong to it
    /// ([`Error::PlacementMismatch`] otherwise). A device tensor placed for a
    /// [`CpuEngine`] is downloaded by the CUDA runtime that owns its memory,
    /// into one dense Host buffer per payload.
    ///
    /// Placing onto a CUDA device first checks that the bytes it allocates
    /// there fit what the device has available, and otherwise returns
    /// [`Error::DeviceMemory`] before any allocation or transfer.
    ///
    /// Why the download needs no CUDA engine: a device payload keeps a
    /// handle to the runtime that allocated it, the owner of the memory. It
    /// never keeps an engine; every device operation still takes the engine
    /// and refuses a payload that engine does not own.
    ///
    /// The engine type picks the storage of the result, so an erased
    /// `&mut dyn Engine` cannot be placed for:
    ///
    /// ```compile_fail
    /// use symtn::sector::U1FusionRule;
    /// use symtn::typed::{Engine, TensorMap};
    ///
    /// fn erased(engine: &mut dyn Engine, tensor: &TensorMap<U1FusionRule, f64>) {
    ///     let _ = tensor.place(engine);
    /// }
    /// ```
    pub fn place<E>(&self, engine: &mut E) -> Result<TensorMap<R, D, S::Dest>, Error>
    where
        S: PlaceExec<D, E>,
    {
        S::place_tensor(engine, EXEC, self)
    }
}

impl<R, D, S> StackedTensorMap<R, D, S> {
    /// This stack on the storage `engine` computes with, with the moves of
    /// [`TensorMap::place`]: one transfer of the whole stack, or none when
    /// it is already there.
    ///
    /// A stack owns its buffer rather than sharing it, so a stack already in
    /// place is copied once where it is (a Host copy, or one device copy into
    /// the same engine, which must own the stack), and an upload copies the
    /// Host buffer into the transfer. Why by reference anyway:
    /// a prepared plan returns its output stack borrowed from its workspace,
    /// and that output must be downloadable where it is.
    pub fn place<E>(&self, engine: &mut E) -> Result<StackedTensorMap<R, D, S::Dest>, Error>
    where
        S: PlaceExec<D, E>,
    {
        S::place_stack(engine, EXEC, self)
    }
}

impl<D: Clone + 'static> PlaceExec<D, CpuEngine> for Vec<D> {
    type Dest = Self;

    fn place_tensor<R>(
        engine: &mut CpuEngine,
        _: ExecToken,
        tensor: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Self>, Error> {
        admit_host_engine(&mut Engines::single(engine))?;
        Ok(tensor.clone())
    }

    fn place_stack<R>(
        engine: &mut CpuEngine,
        _: ExecToken,
        stack: &StackedTensorMap<R, D, Self>,
    ) -> Result<StackedTensorMap<R, D, Self>, Error> {
        admit_host_engine(&mut Engines::single(engine))?;
        Ok(stack.with_storage(stack.storage.clone(), stack.members))
    }
}
