use core::alloc::Layout;
use core::mem::MaybeUninit;
use std::alloc::{alloc_zeroed, handle_alloc_error};

/// Scalars whose all-zero byte pattern is a valid value equal to `Self::zero()`.
///
/// # Safety
///
/// Implementors promise that `len * size_of::<Self>()` zeroed bytes with
/// `Self`'s alignment are `len` valid, initialised values, each equal to the
/// additive zero, and that `Self` is not zero-sized (`alloc_zeroed` with a
/// zero-size layout is undefined behaviour). IEEE floats and `#[repr(C)]`
/// pairs of them satisfy this.
pub unsafe trait ZeroBytes: Copy {}

// SAFETY: IEEE 754 binary64 encodes `+0.0` as all-zero bits, `f64` has no
// padding and no niche, and `size_of::<f64>() == 8 != 0`. Any number of zeroed
// bytes at `align_of::<f64>()` is therefore that many initialised `+0.0`
// values, and `+0.0 == <f64 as Zero>::zero()`.
unsafe impl ZeroBytes for f64 {}
// SAFETY: `num_complex::Complex<T>` is `#[repr(C)] { re: T, im: T }` (num-complex
// 0.4 `src/lib.rs`), so `Complex64` is exactly two `f64` with no padding and no
// niche: all-zero bytes are `0.0 + 0.0i`, which is `Complex64::zero()`.
// `size_of::<Complex64>() == 16 != 0`.
unsafe impl ZeroBytes for num_complex::Complex64 {}
// SAFETY: IEEE 754 binary32 encodes `+0.0` as all-zero bits, `f32` has no
// padding and no niche, and `size_of::<f32>() == 4 != 0`; same argument as the
// `f64` impl above.
unsafe impl ZeroBytes for f32 {}
// SAFETY: same `#[repr(C)]` two-field layout as `Complex64`, over `f32`: no
// padding, no niche, all-zero bytes are `0.0 + 0.0i == Complex32::zero()`, and
// `size_of::<Complex32>() == 8 != 0`.
unsafe impl ZeroBytes for num_complex::Complex32 {}

/// `len` zero scalars zeroed by the allocator (calloc), not by a scalar loop.
///
/// Why not `vec![D::zero(); len]`: std lowers that to `alloc_zeroed` only for
/// types with its private `IsZero` specialisation, which `num_complex`
/// scalars lack, so `Complex64` would be filled by an element loop over `len`.
pub fn zeroed_payload<D: ZeroBytes>(len: usize) -> Vec<D> {
    // Checked here as well so the allocation does not rest on the trait
    // contract alone.
    const {
        assert!(
            size_of::<D>() != 0,
            "ZeroBytes types must not be zero-sized"
        )
    };
    if len == 0 {
        return Vec::new();
    }
    let Ok(layout) = Layout::array::<D>(len) else {
        capacity_overflow()
    };
    // SAFETY: `ZeroBytes` is implemented only for types whose all-zero byte
    // pattern is a valid `D::zero()`; `alloc_zeroed` returns
    // `len * size_of::<D>()` zeroed bytes with `D`'s alignment (a null result
    // is routed to `handle_alloc_error` exactly as `Vec` does), so all `len`
    // elements are initialised before `Vec::from_raw_parts` receives the same
    // pointer with the matching `Layout` (`capacity == len`, same alignment).
    // `len == 0` returned above, so the zero-size allocation path is never
    // taken, and `layout.size() != 0` holds as `alloc_zeroed` requires.
    unsafe {
        let pointer = alloc_zeroed(layout);
        if pointer.is_null() {
            handle_alloc_error(layout);
        }
        Vec::from_raw_parts(pointer.cast::<D>(), len, len)
    }
}

#[cold]
fn capacity_overflow() -> ! {
    panic!("capacity overflow")
}

struct OwnedOverwriteBuffer<D: Copy> {
    data: Vec<D>,
    target_len: usize,
}

impl<D: Copy> OwnedOverwriteBuffer<D> {
    /// Why `data` is cleared: [`Self::finish`] counts `target_len` from its
    /// start.
    fn new(mut data: Vec<D>, target_len: usize) -> Self {
        data.clear();
        Self { data, target_len }
    }

    fn spare_mut(&mut self) -> &mut [MaybeUninit<D>] {
        &mut self.data.spare_capacity_mut()[..self.target_len]
    }

    fn finish(mut self) -> Vec<D> {
        // Why not expose initialized length during replay: an executor error
        // may occur after partial writes. The physical overwrite proof is the
        // only authority that permits the completed buffer to escape.
        unsafe {
            self.data.set_len(self.target_len);
        }
        self.data
    }
}

/// Writes `D::zero()` to every element of `piece` and returns it initialized.
///
/// Why not `<[MaybeUninit<D>]>::write_filled`: it is unstable at the
/// workspace MSRV.
pub(crate) fn write_zeros<D: Copy + num_traits::Zero>(piece: &mut [MaybeUninit<D>]) -> &mut [D] {
    for slot in piece.iter_mut() {
        slot.write(D::zero());
    }
    // SAFETY: the loop above wrote a valid `D` to every element of `piece`,
    // and the returned borrow is `piece`'s own, so nothing can de-initialize
    // an element while the initialized view is live. `D: Copy` has no drop.
    unsafe { piece.assume_init_mut() }
}

/// Runs `write` over `target_len` uninitialized elements and returns them
/// as a `Vec` of length `target_len` on `Ok`; on `Err` or a panic the
/// storage is dropped at length zero.
///
/// The caller's `write` must initialize every element of its argument
/// before returning `Ok`; this is the only obligation the length transition
/// rests on.
pub(crate) fn initialize_owned<D, E>(
    target_len: usize,
    write: impl FnOnce(&mut [MaybeUninit<D>]) -> Result<(), E>,
) -> Result<Vec<D>, E>
where
    D: Copy,
{
    initialize_block(Vec::with_capacity(target_len), target_len, write)
}

/// [`initialize_owned`] in the storage of `block`, whose capacity must hold
/// `target_len` elements and whose contents are discarded.
pub(crate) fn initialize_block<D, E>(
    block: Vec<D>,
    target_len: usize,
    write: impl FnOnce(&mut [MaybeUninit<D>]) -> Result<(), E>,
) -> Result<Vec<D>, E>
where
    D: Copy,
{
    let mut buffer = OwnedOverwriteBuffer::new(block, target_len);
    write(buffer.spare_mut())?;
    Ok(buffer.finish())
}

#[cfg(test)]
mod tests;
