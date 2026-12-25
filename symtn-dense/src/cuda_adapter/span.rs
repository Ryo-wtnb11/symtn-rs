//! Elements inside a live allocation of a raw session, and the copy between
//! two such pieces.

use std::ffi::c_void;
use std::marker::PhantomData;

use tenferro_gpu::cuda::raw::Session;

use super::raw_session::{runtime_error, TfResult};
use super::*;

const OP: &str = "cuda_raw_span";

fn error(message: impl Into<String>) -> tenferro_tensor::Error {
    runtime_error(OP, message.into())
}

/// `len` elements of `T` inside one allocation of the session's engine, which
/// is borrowed for `'a` or lives as long as the session.
#[derive(Debug)]
pub(super) struct Span<'a, T> {
    address: u64,
    len: usize,
    allocation: PhantomData<&'a T>,
}

impl<T> Clone for Span<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Span<'_, T> {}

impl<'a, T> Span<'a, T> {
    fn new(pointer: *mut c_void, bytes: usize, len: usize) -> TfResult<Self> {
        match len.checked_mul(size_of::<T>()) {
            Some(need) if need <= bytes => Ok(Self {
                address: pointer as u64,
                len,
                allocation: PhantomData,
            }),
            _ => Err(error("a buffer exceeds its allocation")),
        }
    }

    /// The first `len` elements of a payload that the caller only reads.
    pub(super) fn read(
        session: &Session<'_>,
        storage: &'a CudaDenseStorage,
        len: usize,
    ) -> TfResult<Self>
    where
        T: CudaScalar,
    {
        let typed = T::typed(&storage.tensor).ok_or_else(|| error("payload dtype"))?;
        let tensor = session.tensor(typed)?;
        Self::new(tensor.raw_ptr(), tensor.byte_len(), len)
    }

    /// The first `len` elements of a payload.
    pub(super) fn write(
        session: &Session<'_>,
        storage: &'a mut CudaDenseStorage,
        len: usize,
    ) -> TfResult<Self>
    where
        T: CudaScalar,
    {
        let typed = T::typed(&storage.tensor).ok_or_else(|| error("payload dtype"))?;
        Self::tensor(session, typed, len)
    }

    /// The first `len` elements of a tensor of this session.
    pub(super) fn tensor(
        session: &Session<'_>,
        tensor: &'a TypedTensor<T>,
        len: usize,
    ) -> TfResult<Self>
    where
        T: TenferroScalar,
    {
        let tensor = session.tensor_mut(tensor)?;
        Self::new(tensor.raw_ptr(), tensor.byte_len(), len)
    }

    /// `len` new elements with no defined contents, freed after the session's
    /// work.
    pub(super) fn scratch<'s: 'a>(session: &Session<'s>, len: usize) -> TfResult<Self> {
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| error("the scratch size overflows"))?;
        session
            .alloc_bytes_uninit(bytes, OP)?
            .with_ptr(|pointer| Self::new(pointer, bytes, len))
    }

    /// The `len` elements from `start` on.
    pub(super) fn at(self, start: usize, len: usize) -> TfResult<Self> {
        if start.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(error("a block lies outside its buffer"));
        }
        Ok(Self {
            address: self.address + (start * size_of::<T>()) as u64,
            len,
            ..self
        })
    }

    /// The same bytes as `i32` words; every payload is aligned for them.
    pub(super) fn words(self) -> Span<'a, i32>
    where
        T: CudaScalar,
    {
        Span {
            address: self.address,
            len: self.len * (size_of::<T>() / size_of::<i32>()),
            allocation: PhantomData,
        }
    }

    fn pointer(self) -> *mut T {
        self.address as usize as *mut T
    }

    /// The address, if this holds `len` elements or more.
    pub(super) fn elements(self, len: usize) -> TfResult<*mut T> {
        self.at(0, len).map(Self::pointer)
    }
}

/// Copies `from` over `to`, two payloads of one length.
#[allow(unsafe_code)]
pub(super) fn copy<D: CudaScalar>(
    session: &Session<'_>,
    to: Span<'_, D>,
    from: Span<'_, D>,
) -> TfResult<()> {
    if to.len != from.len {
        return Err(error("a copy between buffers of two lengths"));
    }
    // SAFETY: both spans lie inside registered allocations of this runtime.
    // They do not overlap: `from` is borrowed shared and `to` exclusively or
    // from the scratch, so they are of distinct storages. The copy runs on the
    // session's stream, in whose order tenferro frees.
    unsafe {
        session.copy_bytes(
            to.pointer().cast::<c_void>(),
            from.pointer().cast::<c_void>(),
            to.len * size_of::<D>(),
            OP,
        )
    }
}
