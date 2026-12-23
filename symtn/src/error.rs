//! The types that describe a failure.
//!
//! Every tensor operation returns [`Error`](crate::Error). A program names a type of
//! this module only where it matches a cause: the payload of an `Error`
//! variant, or its [`source`](std::error::Error::source), recovered with
//! `downcast_ref`. A checked Generic rule keeps its provider's own error in
//! the cause:
//!
//! ```
//! use std::error::Error as _;
//! use symtn::error::CheckedGenericPlanError;
//! use symtn::Error;
//!
//! fn plan_cause<E: std::error::Error + 'static>(
//!     error: &Error,
//! ) -> Option<&CheckedGenericPlanError<E>> {
//!     match error {
//!         Error::CheckedGenericPlan(_) => error.source()?.downcast_ref(),
//!         _ => None,
//!     }
//! }
//! ```
//!
//! The errors of a label, a group or a rule are in [`sector`](crate::sector), beside
//! the type each rejects; the dense-kernel and storage errors are in
//! [`expert`](crate::expert).

pub use crate::facade_error::{Alternative, ExternalError};
pub use crate::tensor_product::CheckedGenericTensorProductError;
pub use crate::typed::{
    BatchError, DecodeError, EncodeError, MemberFault, PayloadRepresentation, SignatureField,
};
pub use symtn_core::{
    CheckedFusionSpaceError, CheckedGenericStructureError, CoreError, FusionAlgebraError,
};
#[cfg(feature = "cuda")]
pub use symtn_dense::CudaEngineError;
pub use symtn_dense::PoolError;
pub use symtn_matrixalgebra::TruncationError;
pub use symtn_tensors::{BraidingOp, CheckedGenericPlanError, OperationError};

/// Error returned by physical-basis expansion and projection.
pub type PhysicalDenseError<E> = symtn_tensors::PhysicalConversionError<E>;
