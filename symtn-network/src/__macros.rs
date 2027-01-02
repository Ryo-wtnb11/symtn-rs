//! What the expansions of [`contract!`](crate::contract),
//! [`network!`](crate::network!) and [`planar!`](crate::planar) share. Not
//! part of the public API.

use symtn::bounds::TensorScalar;
use symtn::Tensor;

pub use symtn::Dest;

/// A written tensor: method auto-deref takes both a tensor and a reference to
/// one (`(w.get(0)?)[i; j]`) to `&Self` or `&mut Self`, which `&(expr)` cannot.
pub trait Operand {
    fn __operand(&self) -> &Self {
        self
    }

    fn __destination(&mut self) -> &mut Self {
        self
    }
}

impl<R, D, S> Operand for Tensor<R, D, S> {}

/// The destination of `-=`.
pub fn subtract<T, D: TensorScalar>(out: &mut T) -> Dest<'_, T, D> {
    Dest::scaled(out, D::from_real(-1.0), D::one())
}
