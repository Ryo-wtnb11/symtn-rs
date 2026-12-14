//! The device-memory admission rule, as pure host arithmetic.
//!
//! Compiled (and tested) without the `cuda` feature, like `cuda_hermitian`,
//! so CI, which only `cargo check`s that feature, still executes the rule
//! that decides how many bytes a placement may allocate on a device.

/// The floor of the headroom kept free on every device: the CUDA context,
/// the cuBLAS/cuSOLVER handles and the NVRTC modules live there, outside the
/// runtime's pool.
pub(crate) const DEVICE_HEADROOM_MIN_BYTES: u64 = 512 << 20;

/// The headroom kept free on a large device, as a fraction `1 / DIVISOR` of
/// its total memory.
pub(crate) const DEVICE_HEADROOM_DIVISOR: u64 = 10;

/// Bytes symtn may still allocate on a device of `total` bytes on which its
/// runtime holds `live` bytes: `total − max(512 MiB, total / 10) − live`,
/// zero when the headroom or the live bytes already exceed it.
pub(crate) fn available_device_bytes(total: u64, live: usize) -> usize {
    let headroom = DEVICE_HEADROOM_MIN_BYTES.max(total / DEVICE_HEADROOM_DIVISOR);
    let budget = usize::try_from(total.saturating_sub(headroom)).unwrap_or(usize::MAX);
    budget.saturating_sub(live)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// Above 5 GiB the tenth dominates: 40 GiB keeps 4 GiB free.
    #[test]
    fn tenth_headroom() {
        let live = 3 << 30;
        assert_eq!(
            available_device_bytes(40 * GIB, live),
            (40 * GIB - 4 * GIB) as usize - live
        );
    }

    /// Below 5 GiB the 512 MiB floor dominates: 2 GiB keeps 512 MiB free.
    #[test]
    fn floor_headroom() {
        assert_eq!(
            available_device_bytes(2 * GIB, 100),
            (2 * GIB - 512 * (1 << 20)) as usize - 100
        );
    }

    /// Live bytes beyond the budget, or a device below the floor, leave none.
    #[test]
    fn exhausted_is_zero() {
        assert_eq!(available_device_bytes(40 * GIB, 37 * GIB as usize), 0);
        assert_eq!(available_device_bytes(256 << 20, 0), 0);
    }
}
