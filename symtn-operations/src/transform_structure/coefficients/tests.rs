use super::*;

#[test]
fn a_payload_never_matches_a_group_created_after_its_source_dropped() {
    type Specs<'a> = std::iter::Empty<(usize, usize, &'a [f64], Option<&'a Arc<[f64]>>)>;
    let source = Arc::new(TreeTransformSpecGroup::<f64>::new(Vec::new()));
    let payload = TreeTransformCoefficients::from_specs(Specs::default())
        .unwrap()
        .built_from(std::slice::from_ref(&source));
    assert!(payload.is_built_from(std::slice::from_ref(&source)));
    drop(source);

    // What: the payload pins nothing, yet a group allocated afterwards,
    // possibly at the freed address, is not taken for its source.
    let later = Arc::new(TreeTransformSpecGroup::<f64>::new(Vec::new()));
    assert!(!payload.is_built_from(std::slice::from_ref(&later)));
    assert!(!payload.is_built_from(&[]));
}

#[test]
fn multi_matrices_are_addressed_by_ordinal_with_no_per_layout_table() {
    // Two Multi specs around a Single, with wide layouts that a
    // per-layout slot table would have charged for.
    let wide = vec![1.0_f64; 64 * 32];
    let small = [2.0_f64; 4];
    let specs = [
        (64usize, 32usize, wide.as_slice(), None),
        (1, 1, &[3.0][..], None),
        (2, 2, &small[..], None),
    ];
    let coefficients = TreeTransformCoefficients::from_specs(specs.iter().copied()).unwrap();

    // What: ordinal `k` is the k-th Multi spec's matrix; the charge is the
    // scalars, the matrix handles and the matrices, nothing per layout.
    assert_eq!(coefficients.matrix(0), Some(wide.as_slice()));
    assert_eq!(coefficients.matrix(1), Some(&small[..]));
    assert_eq!(coefficients.matrix(2), None);
    let arc_control = 2 * core::mem::size_of::<usize>();
    let element = core::mem::size_of::<f64>();
    assert_eq!(
        coefficients.charged_bytes(),
        arc_control
            + core::mem::size_of::<TreeTransformCoefficients<f64>>()
            + if cfg!(feature = "cuda") {
                arc_control
            } else {
                0
            }
            + coefficients.singles.capacity() * element
            + coefficients.matrices.capacity() * core::mem::size_of::<Arc<[f64]>>()
            + (arc_control + wide.len() * element)
            + (arc_control + small.len() * element)
    );
}
