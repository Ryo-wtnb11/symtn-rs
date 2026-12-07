use super::*;

#[test]
fn zeroed_payload_holds_len_zero_values_for_every_scalar_type() {
    // What: `zeroed_payload` returns `len` values bit-equal to the
    // positive zero of each supported scalar; Miri checks that every
    // element is initialised and the allocation layout round-trips.
    for len in [0usize, 1, 7, 64] {
        let real = zeroed_payload::<f64>(len);
        assert_eq!(real.len(), len);
        assert_eq!(real.capacity(), len);
        assert!(real.iter().all(|value| value.to_bits() == 0));

        let complex = zeroed_payload::<num_complex::Complex64>(len);
        assert_eq!(complex.len(), len);
        assert_eq!(complex.capacity(), len);
        assert!(complex
            .iter()
            .all(|value| value.re.to_bits() == 0 && value.im.to_bits() == 0));

        let single = zeroed_payload::<f32>(len);
        assert_eq!(single.len(), len);
        assert_eq!(single.capacity(), len);
        assert!(single.iter().all(|value| value.to_bits() == 0));

        let single_complex = zeroed_payload::<num_complex::Complex32>(len);
        assert_eq!(single_complex.len(), len);
        assert_eq!(single_complex.capacity(), len);
        assert!(single_complex
            .iter()
            .all(|value| value.re.to_bits() == 0 && value.im.to_bits() == 0));
    }
}

#[test]
fn zeroed_payload_vec_can_grow_and_drop() {
    // What: the `alloc_zeroed` allocation carries a `Vec`-compatible
    // layout for every scalar width, so reallocation and drop of the
    // returned buffer are sound (the Miri check).
    fn grow<T: ZeroBytes + Copy + PartialEq + std::fmt::Debug>(len: usize, value: T) {
        let mut values = zeroed_payload::<T>(len);
        values.push(value);
        assert_eq!(values.len(), len + 1);
        assert_eq!(values[len], value);
    }
    grow(5, 1.5_f32);
    grow(5, 1.5_f64);
    grow(3, num_complex::Complex32::new(1.0, 2.0));
    grow(3, num_complex::Complex64::new(1.0, 2.0));
}

#[test]
fn completed_transaction_returns_initialized_values() {
    // What: the sole unsafe length transition follows complete writes and
    // remains suitable for Miri's uninitialized-memory checks.
    let values = initialize_owned(4, |dst| -> Result<(), ()> {
        for (index, slot) in dst.iter_mut().enumerate() {
            slot.write(index + 1);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(values, [1, 2, 3, 4]);
}

#[test]
fn failed_partial_transaction_does_not_return_storage() {
    // What: an error after a partial write drops the length-zero buffer
    // instead of exposing a Vec containing uninitialized elements.
    let result = initialize_owned(4, |dst| {
        dst[0].write(7u64);
        Err("injected writer failure")
    });
    assert_eq!(result, Err("injected writer failure"));
}

#[test]
fn panicking_partial_transaction_cannot_expose_initialized_length() {
    // What: unwinding after a partial write drops only a length-zero Vec;
    // no partially initialized owned output can escape the transaction.
    let result = std::panic::catch_unwind(|| {
        let _ = initialize_owned(4, |dst| -> Result<(), ()> {
            dst[0].write(7u64);
            panic!("injected writer panic");
        });
    });
    assert!(result.is_err());
}
