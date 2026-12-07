use super::*;

type Result = core::result::Result<(), CategoryAdmissionError<FusionAlgebraError>>;

// A style fusion-symbols does not define cannot be constructed, so the
// rejecting wildcard arms are covered by construction, not by a value.
#[test]
fn admission_accepts_exactly_the_known_styles_for_each_mode() {
    let braidings = [
        BraidingStyle::None,
        BraidingStyle::Bosonic,
        BraidingStyle::Fermionic,
        BraidingStyle::Anyonic,
    ];
    for braiding in braidings {
        for fusion in [FusionStyle::Unique, FusionStyle::Simple] {
            for multiplicity_free in [false, true] {
                let result: Result = admit_styles(fusion, braiding, multiplicity_free);
                assert_eq!(result, Ok(()));
            }
        }
        let result: Result = admit_styles(FusionStyle::Generic, braiding, false);
        assert_eq!(result, Ok(()));
        let result: Result = admit_styles(FusionStyle::Generic, braiding, true);
        assert_eq!(
            result,
            Err(CategoryAdmissionError::IncompatibleFusionStyle {
                actual: FusionStyle::Generic
            })
        );
    }
}

// The variant's own Display; no known style reaches it through admission.
#[test]
fn style_rejections_name_the_style() {
    let braiding = CategoryAdmissionError::<FusionAlgebraError>::UnsupportedBraidingStyle {
        actual: BraidingStyle::Anyonic,
    };
    assert_eq!(braiding.to_string(), "unsupported Anyonic braiding style");
    assert!(std::error::Error::source(&braiding).is_none());
}
