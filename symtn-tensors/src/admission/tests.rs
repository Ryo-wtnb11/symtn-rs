use super::*;

#[test]
fn braiding_admission_table() {
    use BraidingOp::{Contraction, Trace};
    use BraidingStyleKind::{Anyonic, Bosonic, Fermionic, NoBraiding};
    // Purpose: ordinary contraction and trace share TensorKit's admission table.
    for op in [Contraction, Trace] {
        for (style, admitted) in [
            (Bosonic, true),
            (Fermionic, true),
            (Anyonic, false),
            (NoBraiding, false),
        ] {
            let expected = if admitted {
                Ok(())
            } else {
                Err(OperationError::UnsupportedContractionBraiding {
                    operation: op,
                    style,
                })
            };
            assert_eq!(admit_braiding(op, style), expected, "{op:?} {style:?}");
        }
    }
}

#[test]
fn checked_generic_admission_checks_identity_before_style() {
    let a = RuleIdentity::of_type::<u8>();
    let b = RuleIdentity::of_type::<u16>();
    assert_eq!(
        admit_checked_generic_providers(&a, &b, [FusionStyleKind::Unique]),
        Err(CoreError::FusionRuleMismatch {
            expected: a.clone(),
            actual: b
        })
    );
    assert_eq!(
        admit_checked_generic_providers(
            &a,
            &a,
            [FusionStyleKind::Generic, FusionStyleKind::Simple]
        ),
        Err(CoreError::UnsupportedFusionStyle {
            expected: FusionStyleKind::Generic,
            actual: FusionStyleKind::Simple
        })
    );
    assert_eq!(
        admit_checked_generic_providers(&a, &a, [FusionStyleKind::Generic; 2]),
        Ok(())
    );
}
