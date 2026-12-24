//! A downstream category with non-real symbols and symmetric braiding, which
//! no shipped rule has: `Z3 × Z3 × fZ2` with trivial F and
//! `R(a, b) = ω^{a₁b₂ − a₂b₁} (−1)^{p_a p_b}`, `ω = e^{2πi/3}`, so
//! `R(a, b) R(b, a) = 1` and `θ_a = R(a, a) = (−1)^{p_a}`.
#![allow(dead_code)]

use fusion_symbols::category::{BraidingStyle, EnumerationError, FusionCategory, FusionStyle};
use num_complex::Complex64;

use crate::sector_types::{CategoryRule, EnumeratedCodec, MultiplicityFreeAdmissionMode};

/// `(a₁, a₂, p)`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Charge(pub u8, pub u8, pub u8);

/// The category under the fusion style it reports: `Unique`, or `Simple`
/// (conservative for one channel per product), which selects the recoupling
/// paths of non-Abelian rules over the same symbols.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Alternating {
    pub simple: bool,
}

pub type AlternatingRule =
    CategoryRule<Alternating, EnumeratedCodec<MultiplicityFreeAdmissionMode>>;

pub fn alternating(simple: bool) -> AlternatingRule {
    CategoryRule::try_new(Alternating { simple }, EnumeratedCodec::new()).unwrap()
}

/// `R(a, b)`.
pub fn braid_phase(a: Charge, b: Charge) -> Complex64 {
    let (re, im) = [
        (1.0, 0.0),
        (-0.5, 0.75_f64.sqrt()),
        (-0.5, -0.75_f64.sqrt()),
    ][usize::from((a.0 * b.1 + 2 * a.1 * b.0) % 3)];
    Complex64::new(re, im) * sign(a.2 * b.2)
}

/// `(−1)^parity`.
pub fn sign(parity: u8) -> f64 {
    if parity.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

impl FusionCategory for Alternating {
    type Object = Charge;
    type Scalar = Complex64;
    type FSymbol = Complex64;
    type RSymbol = Complex64;
    type Fusion<'a> = core::iter::Once<(Charge, u32)>;
    type Error = core::convert::Infallible;

    fn fusion_style(&self) -> FusionStyle {
        if self.simple {
            FusionStyle::Simple
        } else {
            FusionStyle::Unique
        }
    }
    fn braiding_style(&self) -> BraidingStyle {
        BraidingStyle::Fermionic
    }
    fn unit(&self) -> Charge {
        Charge(0, 0, 0)
    }
    fn contains(&self, a: &Charge) -> bool {
        a.0 < 3 && a.1 < 3 && a.2 < 2
    }
    fn dual(&self, a: &Charge) -> Charge {
        Charge((3 - a.0) % 3, (3 - a.1) % 3, a.2)
    }
    fn dim(&self, _: &Charge) -> f64 {
        1.0
    }
    fn frobenius_schur_phase(&self, _: &Charge) -> Result<Complex64, Self::Error> {
        Ok(Complex64::new(1.0, 0.0))
    }
    fn frobenius_schur_indicator(&self, a: &Charge) -> Complex64 {
        Complex64::new(f64::from(u8::from(self.dual(a) == *a)), 0.0)
    }
    fn twist(&self, a: &Charge) -> Result<Complex64, Self::Error> {
        Ok(Complex64::new(sign(a.2), 0.0))
    }
    fn fusion<'a>(&'a self, a: &Charge, b: &Charge) -> Result<Self::Fusion<'a>, Self::Error> {
        let c = Charge((a.0 + b.0) % 3, (a.1 + b.1) % 3, (a.2 + b.2) % 2);
        Ok(core::iter::once((c, 1)))
    }
    fn nsymbol(&self, a: &Charge, b: &Charge, c: &Charge) -> Result<u32, Self::Error> {
        Ok(u32::from(self.fusion(a, b)?.next() == Some((*c, 1))))
    }
    fn has_canonical_unit(&self) -> bool {
        true
    }
    fn f_symbol(
        &self,
        a: &Charge,
        b: &Charge,
        c: &Charge,
        d: &Charge,
        e: &Charge,
        f: &Charge,
    ) -> Result<Complex64, Self::Error> {
        let admissible = self.nsymbol(a, b, e)?
            * self.nsymbol(e, c, d)?
            * self.nsymbol(b, c, f)?
            * self.nsymbol(a, f, d)?;
        Ok(Complex64::new(f64::from(admissible), 0.0))
    }
    fn r_symbol(&self, a: &Charge, b: &Charge, c: &Charge) -> Result<Complex64, Self::Error> {
        Ok(braid_phase(*a, *b) * f64::from(self.nsymbol(a, b, c)?))
    }
    fn object_count(&self) -> Result<Option<u64>, EnumerationError> {
        Ok(Some(18))
    }
    fn object_at(&self, index: u64) -> Result<Charge, EnumerationError> {
        let index = u8::try_from(index)
            .ok()
            .filter(|&index| index < 18)
            .ok_or(EnumerationError::OutOfRange)?;
        Ok(Charge(index / 2 % 3, index / 6, index % 2))
    }
    fn object_index(&self, a: &Charge) -> Result<u64, EnumerationError> {
        assert!(self.contains(a), "foreign object");
        Ok(u64::from(a.2) + 2 * u64::from(a.0) + 6 * u64::from(a.1))
    }
}
