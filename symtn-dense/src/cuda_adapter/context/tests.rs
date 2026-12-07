use super::*;

/// What: templates a workspace kept for one engine are discarded when
/// lent to a context on another engine, and kept for the same engine.
/// The slot metadata stands in for the device buffers, which need a GPU.
#[test]
fn held_templates_of_another_engine_are_discarded_not_lent() {
    let held = |identity| {
        let mut operands = CudaScalarOperands {
            identity: Some(identity),
            ..CudaScalarOperands::default()
        };
        operands.slots[0].element_bytes = 8;
        operands.slots[0].scaled_prefix = Some((1.0_f64.contraction_scalar(), 4));
        operands
    };

    let mut same = held(1);
    same.bind(1);
    assert_eq!(same.identity, Some(1));
    assert_eq!(same.slots[0].element_bytes, 8, "same engine keeps them");

    let mut other = held(1);
    other.bind(2);
    assert_eq!(other.identity, Some(2));
    assert_eq!(other.slots[0].element_bytes, 0, "another engine drops them");
    assert!(other.slots[0].scaled_prefix.is_none());
    assert!(other
        .slots
        .iter()
        .all(|slot| slot.ones.is_none() && slot.zeros.is_none() && slot.scaled.is_none()));
}
